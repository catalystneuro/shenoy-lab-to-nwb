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
