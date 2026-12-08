from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np

# sample rate of the clock of each Blackrock Cerebus system, in Hz
CEREBUS_CLOCK_RATE = 30000.0

# what each position series holds; the interface adds to these what it measures in the data
POSITION_DESCRIPTIONS = dict(
    Eye="x,y position of the eye in the raw units of the eye tracker. The unit is not known, and the values are not "
    "centered on the screen.",
    Cursor="x,y position of the cursor on the screen, in mm.",
    Hand="x,y,z position of the hand, in mm.",
    DecodePos="x,y,z position from the rig's online neural decoder, in mm. NaN when the decoder was off.",
)

# trials columns whose description says how the column is built from the rig's fields
TRIAL_COLUMN_DESCRIPTIONS = dict(
    is_delay_task="the rig's isDelayTask setting, saved with the settings of each trial. It is a setting of the task "
    "and does not say whether the trial had a delay: it is also true in trials without a delay period, where "
    "target_shown_time equals go_cue_time.",
    reach_time="the trial's start_time plus the rig's timeReach setting, in seconds. timeReach is one of the "
    "durations saved with the settings of each trial (in ms in the source). This is not the time of an event in "
    "the trial.",
    target_hold_time="the trial's start_time plus the rig's timeTargetHold setting, in seconds. timeTargetHold is "
    "the duration for which the target has to be held, saved with the settings of each trial (in ms in the "
    "source). This is not the time of an event in the trial; target_held_time is.",
    fail_time="the trial's start_time plus the rig's timeFail setting, in seconds. timeFail is one of the durations "
    "saved with the settings of each trial (in ms in the source). This is not the time of an event in the trial.",
    target_shown_time="time when the target was shown ahead of the go cue: go_cue_time minus the rig's delayTime of "
    "the trial. In trials for which the rig saved no delayTime, such as the trials to the center target, it equals "
    "go_cue_time.",
)


class MatDataExtractor:
    """
    Reads the rig's R struct from a MATLAB v7.3 file.

    R has one element per trial. The rig sampled every signal once per millisecond, and each per-millisecond
    field of a trial has one row per millisecond. The first trialLength rows of a trial are the trial itself. The
    rows after them are the samples the rig saved after the trial ended and before the next trial started, so the
    rows of consecutive trials normally follow each other without a gap. All rows are converted.
    """

    def __init__(self, file_name):
        self.file_name = Path(file_name)
        assert self.file_name.suffix == ".mat"
        self._open_file = h5py.File(self.file_name, "r")
        self.R = self._open_file["R"]
        self._colnames = list(self.R.keys())
        self._no_trials = len(self.R[self._colnames[0]])
        self.session_start = self._convert_matlab_datenum(0)
        self.subject_name = self._chr_convert(self._trial_field("subject", 0)[()])
        self._trial_lengths = np.array(
            [int(self._trial_field("trialLength", i)[0, 0]) for i in range(self._no_trials)]
        )
        # number of rows the rig saved for each trial: the trial and the samples after it
        self._saved_lengths = np.array([self._trial_field("counter", i).shape[0] for i in range(self._no_trials)])
        assert np.all(self._saved_lengths >= self._trial_lengths), "a trial has fewer saved rows than its trialLength"
        self._trial_times = None

    def _trial_field(self, field, trial_no):
        return self.R[self.R[field][trial_no][0]]

    def _chr_convert(self, array):
        if isinstance(array, np.ndarray):
            array = array.flatten()
        out = "".join([chr(i) for i in array])
        return out

    def _convert_matlab_datenum(self, trial_no: int):
        matlab_datenum = self._trial_field("startDateNum", trial_no)[0, 0]
        time = datetime.fromordinal(int(matlab_datenum)) + timedelta(days=matlab_datenum % 1) - timedelta(days=366)
        return time

    def get_trial_times(self, trial_nos: list = None):
        """
        The time of every saved millisecond of each trial, in seconds from the start of the first trial. The first
        trialLength times of a trial are the trial itself, the others are the samples saved after it.
        """
        if self._trial_times is None:
            self._trial_times = []
            for trial_no in range(self._no_trials):
                time_diff = self._convert_matlab_datenum(trial_no) - self.session_start
                time_diff_sec = time_diff.days * 86400 + time_diff.seconds + np.round(time_diff.microseconds * 1e-6, 3)
                self._trial_times.append(time_diff_sec + np.arange(self._saved_lengths[trial_no]) / 1e3)
            for trial_no in range(1, self._no_trials):
                if self._trial_times[trial_no][0] <= self._trial_times[trial_no - 1][-1]:
                    raise ValueError(
                        f"The samples saved after trial {trial_no - 1} run past the start of trial {trial_no}."
                    )
        if trial_nos is None:
            return self._trial_times
        return [self._trial_times[trial_no] for trial_no in trial_nos]

    def _return_array(self, field, element=0):
        if element == 0:
            return [self._trial_field(field, i)[0, 0] for i in range(self._no_trials)]
        else:
            arrays = []
            for i in range(self._no_trials):
                array = self._trial_field(field, i)[()]
                if array.shape[0] != self._saved_lengths[i]:
                    raise ValueError(f"{field} of trial {i} has {array.shape[0]} rows, expected {self._saved_lengths[i]}.")
                arrays.append(array.squeeze(axis=1) if array.shape[1] == 1 else array)
            return arrays

    def get_trial_ids(self):
        return self._return_array("trialNum")

    def _sparse_entries(self, field, trial_no):
        """Row and millisecond of the nonzero entries of a trial's sparse field."""
        sparse = self._trial_field(field, trial_no)
        if "data" not in sparse:  # MATLAB saves an all-zero sparse matrix without data and ir
            empty = np.array([], dtype=int)
            return empty, empty
        data, rows, column_starts = sparse["data"][()], sparse["ir"][()].astype(int), sparse["jc"][()]
        milliseconds = np.searchsorted(column_starts, np.arange(len(data)), side="right") - 1
        if len(column_starts) - 1 != self._saved_lengths[trial_no]:
            raise ValueError(
                f"{field} of trial {trial_no} has {len(column_starts) - 1} columns, expected "
                f"{self._saved_lengths[trial_no]}."
            )
        keep = data >= 1
        return rows[keep], milliseconds[keep]

    def extract_unit_spike_times(self):
        """
        Spike times of the 192 electrodes: spikeRaster holds array 1 (electrodes 0-95) and spikeRaster2 holds
        array 2 (electrodes 96-191). A raster has one row per electrode and one column per millisecond.
        """
        trial_times = self.get_trial_times()
        spike_times_per_trial = [[] for _ in range(192)]
        for trial_no in range(self._no_trials):
            for array_no, field in enumerate(["spikeRaster", "spikeRaster2"]):
                rows, milliseconds = self._sparse_entries(field, trial_no)
                if len(rows) == 0:
                    continue
                order = np.lexsort((milliseconds, rows))
                rows, spike_times = rows[order], trial_times[trial_no][milliseconds[order]]
                boundaries = np.searchsorted(rows, np.arange(97))
                for row in np.unique(rows):
                    spike_times_per_trial[array_no * 96 + row].append(
                        spike_times[boundaries[row] : boundaries[row + 1]]
                    )
        return [np.concatenate(times) if len(times) > 0 else np.array([]) for times in spike_times_per_trial]

    def extract_cerebus_clock(self, array_no: int):
        """
        The clock of one array's Cerebus system against the clock of the trials.

        The rig saved, for every millisecond, the Cerebus timestamp of the neural data it had just received from
        each system (timeCerebusStart for array 1, timeCerebusStart2 for array 2), in samples of that system's
        30 kHz clock. The Cerebus clock restarts at zero whenever a new recording file starts.

        Returns
        -------
        list of (cerebus_seconds, trial_seconds) pairs of arrays, one pair per recording file that has trials,
        in order.
        """
        field = "timeCerebusStart" if array_no == 1 else "timeCerebusStart2"
        cerebus_samples = np.concatenate(self._return_array(field, element=1))
        trial_seconds = np.concatenate(self.get_trial_times())
        valid = cerebus_samples > 0
        cerebus_samples, trial_seconds = cerebus_samples[valid], trial_seconds[valid]
        # the clock only goes backwards when a new recording file starts
        restarts = np.where(np.diff(cerebus_samples) < -CEREBUS_CLOCK_RATE)[0] + 1
        return [
            (samples / CEREBUS_CLOCK_RATE, seconds)
            for samples, seconds in zip(np.split(cerebus_samples, restarts), np.split(trial_seconds, restarts))
        ]

    def extract_behavioral_position(self):
        out_dict = [
            dict(
                name="Eye",
                description=POSITION_DESCRIPTIONS["Eye"],
                data=np.concatenate(self._return_array("eyePos", element=1)),
                conversion=np.nan,
                reference_frame="eye tracker coordinates",
            ),
            dict(
                name="Cursor",
                description=POSITION_DESCRIPTIONS["Cursor"],
                data=np.concatenate(self._return_array("cursorPos", element=1))[:, :2],
                conversion=1e-3,
                reference_frame="screen center",
            ),
            dict(
                name="Hand",
                description=POSITION_DESCRIPTIONS["Hand"],
                data=np.concatenate(self._return_array("handPos", element=1)),
                conversion=1e-3,
                reference_frame="screen center",
            ),
            dict(
                name="DecodePos",
                description=POSITION_DESCRIPTIONS["DecodePos"],
                data=np.concatenate(self._return_array("decodePos", element=1)),
                conversion=1e-3,
                reference_frame="screen center",
            ),
        ]
        return out_dict

    def extract_stimulus(self):
        """1 for every millisecond in which the rig's juice signal was on, 0 otherwise."""
        juice = []
        for trial_no in range(self._no_trials):
            trial_juice = np.zeros(self._saved_lengths[trial_no], dtype="uint8")
            _, milliseconds = self._sparse_entries("juice", trial_no)
            trial_juice[milliseconds] = 1
            juice.append(trial_juice)
        return np.concatenate(juice)

    def extract_target_positions(self):
        """The x,y target position of every trial, in mm."""
        return np.array(
            [self._trial_field("startTrialParams", i)["posTarget"][()].squeeze()[:2] for i in range(self._no_trials)]
        )

    def extract_task_data(self):
        trial_times = self.get_trial_times()
        trial_params = [self._trial_field("startTrialParams", i) for i in range(self._no_trials)]
        out_dict = [
            dict(
                name="is_successful",
                description="whether the trial was successful, from the rig's trial success flag",
                data=self._return_array("isSuccessful"),
            ),
            dict(
                name="task_id",
                description="the rig's task number (taskID). It does not identify the target configuration; see "
                "target_pos and the session description.",
                data=[trlparams["taskID"][0, 0] for no, trlparams in enumerate(trial_params)],
            ),
            dict(
                name="version_id",
                description="the rig's task version number (versionID). It does not identify the target "
                "configuration; see target_pos and the session description.",
                data=[trlparams["versionID"][0, 0] for no, trlparams in enumerate(trial_params)],
            ),
            dict(
                name="save_tag",
                description="the rig's saveTag number. Trials with the same number are consecutive, so it marks "
                "the blocks of trials of a session.",
                data=[int(trlparams["saveTag"][0, 0]) for no, trlparams in enumerate(trial_params)],
            ),
            dict(
                name="decode_on",
                description="the rig's decodeOn flag: whether the rig's online neural decoder was on in the trial",
                data=[bool(trlparams["decodeOn"][0, 0]) for no, trlparams in enumerate(trial_params)],
            ),
            dict(
                name="is_delay_task",
                description=TRIAL_COLUMN_DESCRIPTIONS["is_delay_task"],
                data=[bool(trlparams["isDelayTask"][0, 0]) for no, trlparams in enumerate(trial_params)],
            ),
            dict(
                name="reach_time",
                description=TRIAL_COLUMN_DESCRIPTIONS["reach_time"],
                data=[
                    trial_times[no][0] + trlparams["timeReach"][0, 0] * 1e-3
                    for no, trlparams in enumerate(trial_params)
                ],
            ),
            dict(
                name="target_hold_time",
                description=TRIAL_COLUMN_DESCRIPTIONS["target_hold_time"],
                data=[
                    trial_times[no][0] + trlparams["timeTargetHold"][0, 0] * 1e-3
                    for no, trlparams in enumerate(trial_params)
                ],
            ),
            dict(
                name="fail_time",
                description=TRIAL_COLUMN_DESCRIPTIONS["fail_time"],
                data=[
                    trial_times[no][0] + trlparams["timeFail"][0, 0] * 1e-3
                    for no, trlparams in enumerate(trial_params)
                ],
            ),
            dict(
                name="target_pos",
                description="x,y,z position of the target, in mm from the screen center",
                data=[trlparams["posTarget"][()].squeeze() for trlparams in trial_params],
                index=True,
            ),
            dict(
                name="target_size",
                description="x,y,z size of the target, in mm",
                data=[trlparams["sizeTarget"][()].squeeze() for trlparams in trial_params],
                index=True,
            ),
            dict(
                name="barrier_points",
                description="barrier points location",
                data=[trlparams["barrierPoints"][()].squeeze() for trlparams in trial_params],
                index=True,
            ),
        ]
        return out_dict

    def extract_task_times(self):
        trial_times = self.get_trial_times()
        time_target_on = []
        time_target_acquire = []
        time_target_held = []
        time_target_shown = []
        for i in range(self._no_trials):
            trial_start = trial_times[i][0]
            target_acquire = self._trial_field("timeTargetAcquire", i)
            target_on = self._trial_field("timeTargetOn", i)
            target_held = self._trial_field("timeTargetHeld", i)
            delay_time = self._trial_field("delayTime", i)[0, 0]
            if len(target_acquire.shape) > 1:
                if target_acquire.shape == (1, 1):
                    time_target_acquire.append([target_acquire[0, 0] / 1e3 + trial_start])
                else:
                    time_target_acquire.append((target_acquire[()] / 1e3 + trial_start).squeeze().tolist())
            else:
                time_target_acquire.append([np.nan])
            if len(target_held.shape) > 1:
                time_target_held.append(target_held[0, 0] / 1e3 + trial_start)
            else:
                time_target_held.append(np.nan)
            if len(target_on.shape) > 1:
                time_target_on.append(target_on[0, 0] / 1e3 + trial_start)
            else:
                time_target_on.append(np.nan)
            if np.isnan(delay_time):
                time_target_shown.append(time_target_on[-1])
            else:
                time_target_shown.append(time_target_on[-1] - delay_time / 1e3)
        out_dict = [
            dict(
                name="go_cue_time",
                description="time when the go cue was given",
                data=time_target_on,
            ),
            dict(
                name="target_acquire_times",
                description="times when the target was acquired by the monkey; more than one when the target was "
                "left and acquired again",
                data=time_target_acquire,
                index=True,
            ),
            dict(
                name="target_held_time",
                description="time until which target was held by monkey",
                data=time_target_held,
            ),
            dict(
                name="target_shown_time",
                description=TRIAL_COLUMN_DESCRIPTIONS["target_shown_time"],
                data=time_target_shown,
            ),
        ]
        return out_dict
