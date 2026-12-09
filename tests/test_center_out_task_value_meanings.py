from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from neuroconv.utils import load_dict_from_file
from pynwb import NWBHDF5IO, NWBFile

from center_out_task.value_meanings import add_value_meanings

ANNOTATIONS = load_dict_from_file(Path(__file__).parent.parent / "center_out_task" / "value_meanings.yaml")


def _nwbfile():
    """A file with the categorical trial columns of the center-out conversion, with their types."""
    nwbfile = NWBFile(session_description="test", identifier="test", session_start_time=datetime.now(timezone.utc))
    nwbfile.add_trial_column(name="is_successful", description="test")
    nwbfile.add_trial_column(name="decode_on", description="test")
    nwbfile.add_trial_column(name="is_delay_task", description="test")
    nwbfile.add_trial_column(name="target_pos", description="test", index=True)
    for trial in range(4):
        nwbfile.add_trial(
            start_time=float(trial),
            stop_time=trial + 0.5,
            is_successful=np.uint8(trial % 2),
            decode_on=trial > 1,
            is_delay_task=True,
            target_pos=[80.0, 0.0, 0.0],
        )
    return nwbfile


def test_hed_strings_are_valid():
    hed = pytest.importorskip("hed")
    from hed.errors import ErrorHandler
    from hed.validator import HedValidator

    schema = hed.load_schema_version(ANNOTATIONS["hed_schema_version"])
    validator = HedValidator(schema)
    strings = [
        entry["hed"]
        for columns in ANNOTATIONS["tables"].values()
        for entries in columns.values()
        for entry in entries.values()
        if entry.get("hed")
    ]
    assert strings
    for string in strings:
        issues = validator.validate(
            hed.HedString(string, schema), allow_placeholders=False, error_handler=ErrorHandler(check_for_warnings=True)
        )
        assert issues == [], string


def test_meanings_are_written_and_read_back(tmp_path):
    pytest.importorskip("ndx_hed")
    nwbfile = _nwbfile()
    add_value_meanings(nwbfile=nwbfile, annotations=ANNOTATIONS)
    with NWBHDF5IO(tmp_path / "test.nwb", "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(tmp_path / "test.nwb", "r") as io:
        read = io.read()
        assert read.lab_meta_data["hed_schema"].hed_schema_version == ANNOTATIONS["hed_schema_version"]
        for column, entries in ANNOTATIONS["tables"]["trials"].items():
            table = read.trials.get_meanings_for_column(column)
            assert table.name == f"{column}_meanings"
            assert table["value"].data[:].tolist() == list(entries)
            assert list(table["meaning"].data[:]) == [entry["meaning"] for entry in entries.values()]
            has_hed = any(entry.get("hed") for entry in entries.values())
            assert ("HED" in table.colnames) == has_hed
            if has_hed:
                assert list(table["HED"].data[:]) == [entry.get("hed", "") for entry in entries.values()]
            # every value of the column has a meaning
            assert set(np.asarray(read.trials[column].data[:]).tolist()) <= set(entries)
        assert read.trials.get_meanings_for_column("target_pos") is None
