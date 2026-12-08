from pathlib import Path
from typing import Union

import numpy as np
from neuroconv.basedatainterface import BaseDataInterface
from hdmf.common import DynamicTable
from neuroconv.utils.checks import calculate_regular_series_rate
from pynwb import NWBFile, TimeSeries
from pynwb.base import TimeSeriesReference
from pynwb.behavior import Position
from pynwb.misc import Units

from .matextractor import MatDataExtractor

PathType = Union[str, Path]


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

    def add_to_nwbfile(self, nwbfile: NWBFile, metadata: dict):
        assert isinstance(nwbfile, NWBFile), "'nwbfile' should be of type pynwb.NWBFile"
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
        sample_note = (
            " The series holds every millisecond the rig saved, during the trials and between them. The trials "
            "table gives each trial's start_time and stop_time, and post_trial_stop_time, the time of the last "
            "sample saved after the trial and before the next one."
        )

        # add behavior:
        beh_mod = nwbfile.create_processing_module("behavior", "contains monkey movement data")
        position_container = Position()
        spatial_series_list = []
        # hand, cursor and decoded positions are in mm on the screen; the unit of eye position is not known
        for beh in beh_pos:
            beh = dict(beh, description=beh["description"] + sample_note)
            spatial_series_list.append(position_container.create_spatial_series(**beh, **time_kwargs))
        beh_mod.add(position_container)
        # add stimulus:
        nwbfile.add_stimulus(
            TimeSeries(
                name="juice_reward",
                description="1 for every millisecond in which the rig's juice signal was on, 0 otherwise. The juice "
                "turns on at the end of a rewarded trial and stays on after the trial's stop_time." + sample_note,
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
