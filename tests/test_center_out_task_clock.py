import numpy as np

from center_out_task.center_out_task_nwbconverter import fit_clock


def test_fit_clock_recovers_start_and_rate():
    # a Cerebus clock that runs 270 ppm fast and started 600 s before the first trial, read once per
    # millisecond with up to 1 ms of jitter and a few bad samples
    rng = np.random.default_rng(0)
    trial_seconds = np.arange(0, 1800, 1e-3)
    cerebus_seconds = (trial_seconds + 600.0) / 1.00027 - rng.uniform(0, 1e-3, trial_seconds.size)
    cerebus_seconds[::100000] -= 0.5
    slope, intercept = fit_clock(cerebus_seconds, trial_seconds)
    assert abs(slope - 1.00027) < 1e-7
    assert abs(intercept - (-600.0 + 0.5e-3)) < 1e-4


def _extractor(trial_lengths, saved_lengths, trial_starts):
    """An extractor with made-up trials: trialLength, number of saved rows, and start in seconds of each trial."""
    from datetime import timedelta

    from center_out_task.matextractor import MatDataExtractor

    extractor = MatDataExtractor.__new__(MatDataExtractor)
    extractor._no_trials = len(trial_lengths)
    extractor._trial_lengths = np.array(trial_lengths)
    extractor._saved_lengths = np.array(saved_lengths)
    extractor._trial_times = None
    extractor.session_start = extractor_start = __import__("datetime").datetime(2017, 1, 18, 9, 40, 22)
    extractor._convert_matlab_datenum = lambda trial_no: extractor_start + timedelta(seconds=trial_starts[trial_no])
    return extractor


def test_trial_times_cover_the_samples_saved_after_each_trial():
    # the rig saves 39 ms after each trial, and the next trial starts on the following millisecond
    extractor = _extractor(trial_lengths=[1000, 500, 800], saved_lengths=[1039, 539, 839], trial_starts=[0.0, 1.039, 1.578])
    times = extractor.get_trial_times()
    assert [len(t) for t in times] == [1039, 539, 839]
    assert np.allclose(np.diff(np.concatenate(times)), 1e-3)
    # a trial's own stop is its trialLength, the saved samples run on to just before the next start
    assert np.isclose(times[0][999], 0.999) and np.isclose(times[0][-1], 1.038) and np.isclose(times[1][0], 1.039)


def test_saved_samples_running_into_the_next_trial_are_refused():
    import pytest

    extractor = _extractor(trial_lengths=[1000, 500], saved_lengths=[1039, 539], trial_starts=[0.0, 1.0])
    with pytest.raises(ValueError):
        extractor.get_trial_times()


def _tracked_series(n_frames=3000, constant_frames=()):
    """A 2-column series saved every millisecond from a tracker with a new value every 16 or 17 ms."""
    rng = np.random.default_rng(1)
    frames = rng.uniform(-100, 100, size=(n_frames, 2)).round(2)
    for start, stop in constant_frames:
        frames[start:stop] = [70.0, 1258.5]
    held = np.where(np.arange(n_frames) % 3 == 0, 16, 17)
    return np.repeat(frames, held, axis=0)


def test_repeated_values_are_described_from_the_data():
    from center_out_task.centeroutmatdatainterface import describe_repeated_values

    data = _tracked_series(constant_frames=[(300, 900)])
    text = describe_repeated_values(data, max_target_distance=120.0)
    assert "holds the constant value (70, 1258.5) in 20% of its samples, for up to 10 s at a time." in text
    assert "This value is 1260 mm from the screen center in x,y, and the farthest target of this session is 120 mm" in text
    assert "Outside those samples, the value changes less often than once per millisecond: 100.0% of the runs" in text
    assert "are 16 or 17 samples long (16.7 ms on average), so the series has a new value about 60 times per second." in text
    # without a target distance, as for the eye, the value is not compared with the targets
    assert "screen center" not in describe_repeated_values(data)


def test_statements_the_data_do_not_show_are_left_out():
    from center_out_task.centeroutmatdatainterface import describe_repeated_values

    # no constant value: only the update interval is stated
    text = describe_repeated_values(_tracked_series(), max_target_distance=120.0)
    assert "constant value" not in text and text.startswith(" The value changes less often")
    # a series with a new value every millisecond, and one that is all NaN, get no sentence
    rng = np.random.default_rng(2)
    assert describe_repeated_values(rng.uniform(size=(5000, 3))) == ""
    assert describe_repeated_values(np.full((5000, 3), np.nan)) == ""


def test_position_descriptions_end_their_sentences():
    from center_out_task.centeroutmatdatainterface import SAMPLE_NOTE, position_description
    from center_out_task.matextractor import POSITION_DESCRIPTIONS

    assert all(text.endswith(".") for text in POSITION_DESCRIPTIONS.values())
    # the decoded position is not measured
    data = np.full((100, 3), np.nan)
    assert position_description("DecodePos", data, 120.0) == POSITION_DESCRIPTIONS["DecodePos"] + SAMPLE_NOTE


def test_trial_columns_built_from_settings_say_so():
    from center_out_task.matextractor import TRIAL_COLUMN_DESCRIPTIONS

    for column, setting in (("reach_time", "timeReach"), ("target_hold_time", "timeTargetHold"), ("fail_time", "timeFail")):
        text = TRIAL_COLUMN_DESCRIPTIONS[column]
        assert text.startswith(f"the trial's start_time plus the rig's {setting} setting, in seconds.")
        assert "not the time of an event" in text
    assert "does not say whether the trial had a delay" in TRIAL_COLUMN_DESCRIPTIONS["is_delay_task"]
    assert "equals go_cue_time" in TRIAL_COLUMN_DESCRIPTIONS["target_shown_time"]


def test_constant_written_as_nan_keeps_everything_else():
    from center_out_task.centeroutmatdatainterface import describe_repeated_values, prepare_position_series

    source = _tracked_series(constant_frames=[(300, 900)])
    constant_rows = np.all(source == [70.0, 1258.5], axis=1)
    unchanged, plain = prepare_position_series("Cursor", source, 120.0)
    assert unchanged is source and "holds the constant value (70, 1258.5) in 20% of its samples" in plain
    data, text = prepare_position_series("Cursor", source, 120.0, constant_to_nan=True)
    # the constant samples, and only they, are NaN in all coordinates; the source array is not touched
    assert np.all(np.isnan(data[constant_rows])) and np.array_equal(data[~constant_rows], source[~constant_rows])
    assert not np.isnan(source).any()
    assert "The series holds the constant value" not in text
    assert (
        " 20% of the samples are NaN, for up to 10 s at a time: the source holds the constant value (70, 1258.5) "
        "there, and the conversion writes NaN in its place. That value is 1260 mm from the screen center in x,y"
    ) in text
    # the update interval is the one measured without NaN
    interval = lambda t: t[t.index("Outside those samples") :]
    assert interval(text) == interval(plain) and "16 or 17 samples long" in text
    # a series that already has NaN in place of the constant gives the same update interval
    assert interval(plain).replace("Outside those samples, the", "The") == describe_repeated_values(data).strip()


def test_constant_close_to_real_values_is_not_written_as_nan():
    import pytest

    from center_out_task.centeroutmatdatainterface import prepare_position_series

    # the constant (0, 0) lies among the real values, which are within 100 of it
    rng = np.random.default_rng(3)
    frames = rng.uniform(-100, 100, size=(3000, 2)).round(2)
    frames[300:900] = 0.0
    source = np.repeat(frames, 17, axis=0)
    with pytest.warns(UserWarning, match="closer than 500"):
        data, text = prepare_position_series("Eye", source, constant_to_nan=True)
    assert data is source and "The series holds the constant value (0, 0) in 20% of its samples" in text
    # only whole rows count: a sample with one coordinate equal to the constant stays
    source = _tracked_series(constant_frames=[(300, 900)])
    source[100:117] = [70.0, 5.0]
    data, _ = prepare_position_series("Cursor", source, 120.0, constant_to_nan=True)
    assert np.array_equal(data[100:117], source[100:117])
    # a series without a constant value is written as it is, and DecodePos is refused
    plain = _tracked_series()
    assert prepare_position_series("Hand", plain, 120.0, constant_to_nan=True)[0] is plain
    with pytest.raises(ValueError):
        prepare_position_series("DecodePos", np.full((100, 3), np.nan), 120.0, constant_to_nan=True)


def test_interface_takes_the_series_to_write_as_nan():
    import pytest

    from center_out_task.centeroutmatdatainterface import CenterOutMatDataInterface

    interface = CenterOutMatDataInterface.__new__(CenterOutMatDataInterface)
    schema = interface.get_conversion_options_schema()
    assert "constant_to_nan" in schema["properties"] and "constant_to_nan" not in schema.get("required", [])
    from pynwb.testing.mock.file import mock_NWBFile

    with pytest.raises(ValueError, match="choose from"):
        interface.add_to_nwbfile(mock_NWBFile(), {}, constant_to_nan=["DecodePos"])
    # all three series are written with NaN unless the call says otherwise
    import inspect

    from center_out_task.center_out_task_convert_session import session_to_nwb

    assert inspect.signature(interface.add_to_nwbfile).parameters["constant_to_nan"].default is None
    assert inspect.signature(session_to_nwb).parameters["constant_to_nan"].default is None
