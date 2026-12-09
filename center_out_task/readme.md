## Center-out task conversion

This pipeline converts the delayed center-out reaching sessions of Even-Chen, Sheffer et al. (2019),
[doi:10.1371/journal.pcbi.1006808](https://doi.org/10.1371/journal.pcbi.1006808), published as
[DANDI:000121](https://dandiarchive.org/dandiset/000121). It runs on current
[NeuroConv](https://github.com/catalystneuro/neuroconv).

### Environment

```shell
conda env create -f center_out_task/environment.yaml
conda activate shenoy_lab_to_nwb_env
```

### Source data

One folder per session, laid out like the session folders of the lab's Google Drive share after the
session's zip file is extracted:

| File | Content |
| --- | --- |
| `R_<date>_<n>.mat` | The rig's R struct, one element per trial, saved as MATLAB v7.3. It holds the trial parameters and events, hand, cursor and eye position, the spike rasters of both arrays, and the Cerebus timestamps of both arrays for every millisecond. |
| `cerebus/M1/<name><nnn>.ns3` | The 2 kHz recording of the M1 array, one file per recording file of the session. The file name ends in the file's number. |
| `cerebus/PMd/<name><nnn>.ns3` | The 2 kHz recording of the PMd array. |

The `.nev`, `.ns5`, `.ccf` and `rawdata_*.tgz` files of a session are not used.

### Conversion

Run this from the root of the repository:

```python
from center_out_task.center_out_task_convert_session import session_to_nwb

session_to_nwb(
    data_dir_path="/path/to/2017-01-18",
    output_dir_path="/path/to/nwb",
)
```

This writes `sub-<subject>_ses-<session start>_behavior+ecephys.nwb` to the output folder. Some session
folders hold more than one mat file. Pass `mat_file_path` to choose one. Pass `subject_id` to replace
the subject name saved in the mat file.

### Content of the files

- Trials, hand, cursor and eye position, the juice signal and the spike times are on the rig's clock.
  Time zero is the start of the first trial.
- The rig saved every millisecond, during the trials and between them. The position series, the juice
  signal and the spike times hold all saved milliseconds. A trial's `start_time` and `stop_time` are the
  trial itself. Its `post_trial_stop_time` is the time of the last sample saved after the trial and
  before the next one. The trials' `timeseries` column references each trial's own samples.
- Units are threshold crossings from the rig's spike rasters, one unit per electrode, with one bin per
  millisecond. They are not sorted. Units 0-95 are the M1 array and units 96-191 are the PMd array.
  `obs_intervals` are the stretches of consecutive saved milliseconds.
- Each array was recorded by its own Blackrock Cerebus system. The starting time and rate of each LFP
  series place it on the rig's clock. They come from a line fit to the Cerebus timestamps that the rig
  saved for every millisecond. A recording file that holds no saved millisecond is placed directly
  after or before the neighboring file of its array, and its description says so.
- Hand, cursor and target positions are in mm. The unit of eye position is not known.
- The hand, cursor and eye series are saved every millisecond, but their values change less often, and
  for part of a session the source holds one constant value in them: (0, 0) for the eye, and a position
  more than a meter from the screen center for the hand and the cursor. The conversion writes NaN in
  these samples. A sample is written as NaN only when all its coordinates equal the constant value, and
  only when no other sample of the series is within 500 of that value. `constant_to_nan` of
  `session_to_nwb` names the series for which this is done; the default is all three.
- The description of each of these series states what the conversion measures in its data: the share of
  NaN samples, their longest stretch and the constant value the source holds there, and the interval at
  which the other values change. A statement is left out for a series whose data do not show it.
