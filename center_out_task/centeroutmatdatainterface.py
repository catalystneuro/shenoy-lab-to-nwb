from pathlib import Path
import warnings
from typing import List, Optional, Union

import numpy as np
from neuroconv.basedatainterface import BaseDataInterface
from hdmf.common import DynamicTable
from neuroconv.utils.checks import calculate_regular_series_rate
from pynwb import NWBFile, TimeSeries
from pynwb.base import TimeSeriesReference
from pynwb.behavior import Position
from pynwb.misc import Units

from .matextractor import POSITION_DESCRIPTIONS, MatDataExtractor

PathType = Union[str, Path]

SAMPLE_NOTE = (
    " The series holds every millisecond the rig saved, during the trials and between them. The trials "
    "table gives each trial's start_time and stop_time, and post_trial_stop_time, the time of the last "
    "sample saved after the trial and before the next one."
)
# the series whose repeated values are measured and described, and whether they are in mm from the screen center
MEASURED_POSITION_SERIES = dict(Hand=True, Cursor=True, Eye=False)
# a constant value is described when it fills at least this fraction of a series and this many times as many
# samples as any other value
MIN_CONSTANT_FRACTION = 1e-4
MIN_CONSTANT_RATIO = 5
# the update interval is described when at least this fraction of the runs has one of two neighboring lengths
MIN_REGULAR_RUN_FRACTION = 0.95
# a constant value is replaced with NaN only when no other sample of the series is this close to it, in the unit
# of the series
MIN_CONSTANT_ISOLATION = 500.0


def measure_repeated_values(data):
    """
    How a position series, saved once per millisecond, repeats its values.

    A run is a stretch of consecutive samples with the same value. Samples with NaN are left out. Returns a dict:

    - constant: the most frequent value, when it fills at least MIN_CONSTANT_FRACTION of the samples and
      MIN_CONSTANT_RATIO times as many samples as any other value, else None. With it come constant_rows (which
      samples hold it, in all coordinates), constant_fraction (their share of all samples), constant_longest_run
      (in samples) and constant_isolation (the distance from the constant to the nearest other value).
    - interval: the lengths of the other runs, when at least MIN_REGULAR_RUN_FRACTION of them have one of two
      neighboring lengths above one sample, else None: shorter (the shorter of the two lengths), fraction (the
      share of the runs with these lengths) and mean (their mean length, in samples).
    """
    data = np.asarray(data)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    measurement = dict(constant=None, interval=None)
    if data.shape[0] < 2:
        return measurement
    both_nan = np.isnan(data[1:]) & np.isnan(data[:-1])
    changed = np.any((data[1:] != data[:-1]) & ~both_nan, axis=1)
    starts = np.concatenate([[0], np.flatnonzero(changed) + 1])
    lengths = np.diff(np.concatenate([starts, [data.shape[0]]]))
    values = data[starts] + 0.0  # -0.0 counts as 0.0
    valid = ~np.any(np.isnan(values), axis=1)
    values, lengths = values[valid], lengths[valid]
    if len(lengths) == 0:
        return measurement

    distinct, inverse = np.unique(values, axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    samples_per_value = np.bincount(inverse, weights=lengths)
    most_frequent = int(np.argmax(samples_per_value))
    fraction = samples_per_value[most_frequent] / data.shape[0]
    others = np.delete(samples_per_value, most_frequent)
    has_constant = fraction >= MIN_CONSTANT_FRACTION and (
        len(others) == 0 or samples_per_value[most_frequent] >= MIN_CONSTANT_RATIO * others.max()
    )
    if has_constant:
        constant = distinct[most_frequent]
        other_values = np.delete(distinct, most_frequent, axis=0)
        measurement.update(
            constant=constant,
            constant_rows=np.all(data == constant, axis=1),
            constant_fraction=float(fraction),
            constant_longest_run=int(lengths[inverse == most_frequent].max()),
            constant_isolation=(
                float(np.linalg.norm(other_values - constant, axis=1).min()) if len(other_values) > 0 else np.inf
            ),
        )
        lengths = lengths[inverse != most_frequent]

    if len(lengths) > 0:
        counts = np.bincount(lengths)
        pair_counts = counts[:-1] + counts[1:] if len(counts) > 1 else counts
        shorter = int(np.argmax(pair_counts))
        regular = (lengths == shorter) | (lengths == shorter + 1)
        if shorter >= 2 and np.mean(regular) >= MIN_REGULAR_RUN_FRACTION:
            measurement["interval"] = dict(
                shorter=shorter, fraction=float(np.mean(regular)), mean=float(np.mean(lengths[regular]))
            )
    return measurement


def describe_repeated_values(data, max_target_distance=None, constant_to_nan=False, measurement=None):
    """
    Sentences that state how a position series, saved once per millisecond, repeats its values.

    Every number in them is measured in the data (see measure_repeated_values), and a sentence is left out where
    the data do not show it. With max_target_distance, the largest distance in mm of a target from the screen
    center, the distance of the constant value from the center in x,y is stated next to it when it is larger.
    With constant_to_nan the sentences are those of a series written with NaN in place of the constant value;
    data is still the series as the source holds it. Returns an empty string, or the sentences with a leading
    space.
    """
    if measurement is None:
        measurement = measure_repeated_values(data)
    description = ""
    constant = measurement["constant"]
    if constant is not None:
        value = ", ".join(f"{x:g}" for x in constant)
        percent = f"{100 * measurement['constant_fraction']:.3g}"
        longest = f"{measurement['constant_longest_run'] / 1e3:.4g}"
        if constant_to_nan:
            description += (
                f" {percent}% of the samples are NaN, for up to {longest} s at a time: the source holds the "
                f"constant value ({value}) there, and the conversion writes NaN in its place."
            )
        else:
            description += (
                f" The series holds the constant value ({value}) in {percent}% of its samples, for up to "
                f"{longest} s at a time."
            )
        distance = float(np.linalg.norm(constant[:2]))
        if max_target_distance is not None and distance > max_target_distance:
            description += (
                f" {'That' if constant_to_nan else 'This'} value is {distance:.0f} mm from the screen center in "
                f"x,y, and the farthest target of this session is {max_target_distance:.0f} mm from the center."
            )
    interval = measurement["interval"]
    if interval is not None:
        percent = np.floor(1000 * interval["fraction"]) / 10
        description += (
            f" {'Outside those samples, the' if constant is not None else 'The'} value changes less often than once "
            f"per millisecond: {percent:.1f}% of the runs of consecutive samples with the same value are "
            f"{interval['shorter']} or {interval['shorter'] + 1} samples long ({interval['mean']:.1f} ms on average), "
            f"so the series has a new value about {1e3 / interval['mean']:.0f} times per second."
        )
    return description


def prepare_position_series(name, data, max_target_distance=None, constant_to_nan=False):
    """
    The data and the description of one position series as they are written to the file.

    The description says what the series holds, when it was saved and how its values repeat. With constant_to_nan
    the samples that hold the constant value of the series, in all coordinates, are written as NaN, and the
    description says so. When another sample of the series is within MIN_CONSTANT_ISOLATION of the constant value,
    the constant could be a real position: the series is then written as the source holds it, with a warning, and
    its description states the constant value. A series without a constant value is also written as it is.
    """
    description = POSITION_DESCRIPTIONS[name] + SAMPLE_NOTE
    if name not in MEASURED_POSITION_SERIES:
        if constant_to_nan:
            raise ValueError(
                f"{name} has no constant value to write as NaN: choose from {list(MEASURED_POSITION_SERIES)}."
            )
        return data, description
    measurement = measure_repeated_values(data)
    in_mm = MEASURED_POSITION_SERIES[name]
    constant_to_nan = bool(constant_to_nan) and measurement["constant"] is not None
    if constant_to_nan and measurement["constant_isolation"] < MIN_CONSTANT_ISOLATION:
        warnings.warn(
            f"{name}: a sample is {measurement['constant_isolation']:g} from the constant value "
            f"{measurement['constant'].tolist()}, closer than {MIN_CONSTANT_ISOLATION:g}, so the constant is not "
            f"written as NaN."
        )
        constant_to_nan = False
    if constant_to_nan:
        data = np.array(data, dtype=float)
        data[measurement["constant_rows"]] = np.nan
    description += describe_repeated_values(
        data, max_target_distance if in_mm else None, constant_to_nan=constant_to_nan, measurement=measurement
    )
    return data, description


def position_description(name, data, max_target_distance=None, constant_to_nan=False):
    """The description of one position series: what it holds, when it was saved and how its values repeat."""
    return prepare_position_series(name, data, max_target_distance, constant_to_nan)[1]


class CenterOutMatDataInterface(BaseDataInterface):
    def __init__(self, filename: PathType):
        super().__init__()
        self.file_path = Path(filename)
        assert self.file_path.suffix == ".mat", "file_path should be a .mat"
        assert self.file_path.exists(), "file_path does not exist"
        self.mat_extractor = MatDataExtractor(self.file_path)

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata["NWBFile"]["session_start_time"] = self.mat_extractor.session_start
        metadata["NWBFile"]["session_description"] = self.describe_target_configuration()
        metadata["Subject"] = dict(subject_id=self.mat_extractor.subject_name)
        return metadata

    def describe_target_configuration(self):
        """A sentence that states the target layout of the session, from the target positions of its trials."""
        positions = self.mat_extractor.extract_target_positions()
        targets, counts = np.unique(np.round(positions, 2), axis=0, return_counts=True)
        peripheral = np.any(targets != 0, axis=1)
        targets, counts = targets[peripheral], counts[peripheral]
        distances = np.round(np.linalg.norm(targets, axis=1), 1)
        description = (
            f"Delayed center-out reaching. The trials of this session have {len(targets)} target positions away "
            f"from the center (trials column target_pos, x,y,z in mm)."
        )
        for axis, other in enumerate(["y", "x"]):
            on_axis = targets[:, 1 - axis] == 0
            if np.all(on_axis):
                description += f" All of them are on the {'xy'[axis]} axis ({other} = 0)."
            elif np.sum(counts[on_axis]) > 0.8 * np.sum(counts):
                description += (
                    f" {int(np.sum(on_axis))} of them are on the {'xy'[axis]} axis ({other} = 0) and hold "
                    f"{int(np.sum(counts[on_axis]))} of the {int(np.sum(counts))} trials to these positions."
                )
        ring_text = ", ".join(
            f"{int(np.sum(distances == distance))} at {distance:g} mm" for distance in np.unique(distances)
        )
        description += f" Number of target positions at each distance from the center: {ring_text}."
        return description

    def add_to_nwbfile(self, nwbfile: NWBFile, metadata: dict, constant_to_nan: Optional[List[str]] = None):
        """
        constant_to_nan names the position series whose constant value is written as NaN, see
        prepare_position_series. By default these are all three series that have one: "Eye", "Hand" and "Cursor".
        Pass fewer names, or an empty list, to write the other series as the source holds them.
        """
        assert isinstance(nwbfile, NWBFile), "'nwbfile' should be of type pynwb.NWBFile"
        constant_to_nan = list(MEASURED_POSITION_SERIES) if constant_to_nan is None else list(constant_to_nan)
        unknown = sorted(set(constant_to_nan) - set(MEASURED_POSITION_SERIES))
        if unknown:
            raise ValueError(f"constant_to_nan names {unknown}: choose from {list(MEASURED_POSITION_SERIES)}.")
        extractor = self.mat_extractor
        beh_pos = extractor.extract_behavioral_position()
        stim_pos = extractor.extract_stimulus()
        # the times of all saved samples of each trial: the trial itself, then the samples saved after it
        trial_times = extractor.get_trial_times()
        trial_times_all = np.concatenate(trial_times)
        trial_lengths, saved_lengths = extractor._trial_lengths, extractor._saved_lengths
        task_data = extractor.extract_task_data()
        task_times_data = extractor.extract_task_times()
        spike_times = extractor.extract_unit_spike_times()

        # The rig normally saved every millisecond from the first trial on, and then one rate describes the times.
        rate = calculate_regular_series_rate(trial_times_all)
        if rate is not None:
            time_kwargs = dict(starting_time=float(trial_times_all[0]), rate=rate)
        else:
            time_kwargs = dict(timestamps=trial_times_all)
        # the tracker values repeat between updates and hold one constant value for long stretches; the
        # descriptions state what the data of this session show
        max_target_distance = float(np.linalg.norm(extractor.extract_target_positions(), axis=1).max())

        # add behavior:
        beh_mod = nwbfile.create_processing_module("behavior", "contains monkey movement data")
        position_container = Position()
        spatial_series_list = []
        # hand, cursor and decoded positions are in mm on the screen; the unit of eye position is not known
        for beh in beh_pos:
            data, description = prepare_position_series(
                beh["name"], beh["data"], max_target_distance, constant_to_nan=beh["name"] in constant_to_nan
            )
            beh = dict(beh, data=data, description=description)
            spatial_series_list.append(position_container.create_spatial_series(**beh, **time_kwargs))
        beh_mod.add(position_container)
        # add stimulus:
        nwbfile.add_stimulus(
            TimeSeries(
                name="juice_reward",
                description="1 for every millisecond in which the rig's juice signal was on, 0 otherwise. The juice "
                "turns on at the end of a rewarded trial and stays on after the trial's stop_time." + SAMPLE_NOTE,
                data=stim_pos,
                unit="n.a.",
                **time_kwargs,
            )
        )
        # add trials:
        columns = task_data + task_times_data
        columns.append(
            dict(
                name="post_trial_stop_time",
                description="time of the last sample the rig saved after this trial and before the next one. The "
                "position series, the juice signal and the spike times continue from stop_time to this time. It is "
                "far from stop_time where the rig kept saving while no trial was running.",
                data=[times[-1] for times in trial_times],
            )
        )
        for col_details in columns:
            col_det = dict(name=col_details["name"], description=col_details["description"])
            if "index" in col_details:
                col_det.update(index=col_details["index"])
            nwbfile.add_trial_column(**col_det)
        # Each trial references its own samples in the series: the samples from start_time up to, not including,
        # the one at stop_time, as in the files published before. The references are built here because pynwb
        # computes them from rounded times when a series has a rate.
        sample_offsets = np.concatenate([[0], np.cumsum(saved_lengths)[:-1]])
        for trial_no in range(extractor._no_trials):
            col_details_dict = {i["name"]: i["data"][trial_no] for i in columns}
            col_details_dict.update(
                start_time=trial_times[trial_no][0],
                stop_time=trial_times[trial_no][trial_lengths[trial_no] - 1],
                timeseries=[
                    TimeSeriesReference(int(sample_offsets[trial_no]), int(trial_lengths[trial_no] - 1), series)
                    for series in spatial_series_list
                ],
            )
            DynamicTable.add_row(nwbfile.trials, **col_details_dict)

        # add units:
        # spikeRaster (units 0-95) is on electrode rows 0-95 (M1) and spikeRaster2 (units 96-191) is on electrode
        # rows 96-191 (PMd). Each unit takes its electrode group from its own electrode row.
        assert len(nwbfile.electrodes) == 192, "the electrodes of both arrays must be added before the units"
        nwbfile.units = Units(
            name="units",
            description="Threshold crossings on each electrode from the rig's spike rasters, not sorted, one unit "
            "per electrode. The rasters have one bin per millisecond and cover every millisecond the rig saved, "
            "during the trials and between them. obs_intervals are the stretches of saved milliseconds.",
            resolution=1e-3,
        )
        # one observation interval per stretch of consecutive saved milliseconds
        first_times = np.array([times[0] for times in trial_times])
        last_times = np.array([times[-1] for times in trial_times])
        breaks = np.where(first_times[1:] - last_times[:-1] > 1.5e-3)[0] + 1
        obs_intervals = np.column_stack(
            [first_times[np.concatenate([[0], breaks])], last_times[np.concatenate([breaks - 1, [len(last_times) - 1]])]]
        )
        for no, unit_sp_times in enumerate(spike_times):
            nwbfile.add_unit(
                spike_times=unit_sp_times,
                electrodes=[no],
                electrode_group=nwbfile.electrodes["group"][no],
                obs_intervals=obs_intervals,
            )
