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
