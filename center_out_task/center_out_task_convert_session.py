from datetime import datetime
from pathlib import Path

import h5py
from neuroconv.utils import load_dict_from_file, dict_deep_update
from pytz import timezone

from center_out_task.center_out_task_nwbconverter import CenterOutNWBConverter
from center_out_task.centeroutblackrockrecordingdatainterface import ARRAYS

DATES_OF_BIRTH = dict()


def find_mat_file(data_dir_path: Path):
    """The session's R struct file. Only MATLAB v7.3 files can be read."""
    mat_file_paths = [path for path in sorted(data_dir_path.glob("**/R*.mat")) if h5py.is_hdf5(path)]
    if len(mat_file_paths) != 1:
        raise ValueError(
            f"Expected one MATLAB v7.3 file named R*.mat in {data_dir_path}, found {len(mat_file_paths)}: "
            f"{[path.name for path in mat_file_paths]}. Pass mat_file_path."
        )
    return mat_file_paths[0]


def session_to_nwb(
    *, data_dir_path, output_dir_path, mat_file_path=None, subject_id=None, lfp_notes=None, constant_to_nan=None
):
    """
    Convert one center-out task session.

    data_dir_path holds the session's mat file, named like "R_2017-01-18_1.mat", and the 2 kHz recordings of
    each array in a folder named after the array, like "cerebus/M1/2017-01-18_M1_001.ns3" and
    "cerebus/PMd/2017-01-18_PMd_001.ns3", one file per recording file of the session. When the folder holds
    more than one readable mat file, pass mat_file_path. subject_id replaces the
    subject name saved in the mat file. lfp_notes maps the name of an LFP series, like "PMd_1", to a sentence
    that is added to its description. constant_to_nan lists the position series whose constant value is written
    as NaN. By default these are "Eye", "Hand" and "Cursor"; pass fewer names, or an empty list, to write the
    other series as the source holds them.
    """
    data_dir_path = Path(data_dir_path)
    output_dir_path = Path(output_dir_path)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    mat_file_path = find_mat_file(data_dir_path) if mat_file_path is None else Path(mat_file_path)

    source_data, conversion_options = {}, {}
    for array_name in ARRAYS:
        file_paths = sorted(path for path in data_dir_path.glob("**/*.ns3") if array_name in path.parent.name)
        for file_path in file_paths:
            # recording files end in their number, like 20151015-144934-002.ns3 and 2017-01-18_M1_001.ns3
            segment = int(file_path.stem[-3:])
            datainterface_key = f"{array_name}_{segment}"
            if datainterface_key in source_data:
                raise ValueError(f"Two recording files of array {array_name} in {data_dir_path} have number {segment}.")
            source_data[datainterface_key] = dict(
                file_path=file_path,
                array_name=array_name,
                segment=segment,
                es_key=f"ElectricalSeries{datainterface_key}",
            )
            conversion_options[datainterface_key] = dict(parent_container="processing/LFP")
    source_data["Mat"] = dict(filename=mat_file_path)
    if constant_to_nan is not None:
        conversion_options["Mat"] = dict(constant_to_nan=list(constant_to_nan))

    converter = CenterOutNWBConverter(source_data=source_data)
    metadata = converter.get_metadata(use_new_metadata_format=False)

    for series_name, note in (lfp_notes or {}).items():
        es_metadata = metadata["Ecephys"][f"ElectricalSeries{series_name}"]
        es_metadata["description"] = f"{es_metadata['description']} {note}"
    if converter.stretches_without_recording:
        stretches = "; ".join(
            f"array {stretch['array']} from {stretch['start']:.3f} s to {stretch['stop']:.3f} s"
            for stretch in converter.stretches_without_recording
        )
        metadata["NWBFile"]["notes"] = (
            f"The session folder has no 2 kHz recording file for part of the session, so there is no LFP for "
            f"{stretches}. The Cerebus systems recorded that part in another format."
        )

    editable_metadata_path = Path(__file__).parent / "center_out_task_metadata.yaml"
    editable_metadata = load_dict_from_file(editable_metadata_path)
    metadata = dict_deep_update(metadata, editable_metadata)

    # the rig saved the start of each trial in local time
    pst = timezone("US/Pacific")
    session_start_time = metadata["NWBFile"]["session_start_time"]
    if isinstance(session_start_time, str):
        session_start_time = datetime.fromisoformat(session_start_time)
    metadata["NWBFile"]["session_start_time"] = pst.localize(session_start_time.replace(tzinfo=None))
    metadata["NWBFile"]["session_id"] = session_start_time.strftime("%Y%m%dT%H%M%S")
    if subject_id is not None:
        metadata["Subject"]["subject_id"] = subject_id
    subject_id = metadata["Subject"]["subject_id"]
    if subject_id in DATES_OF_BIRTH:
        metadata["Subject"]["date_of_birth"] = pst.localize(DATES_OF_BIRTH[subject_id])
    else:
        # age unknown: an ISO 8601 interval with both ends unspecified
        metadata["Subject"]["age"] = "/"

    nwbfile_path = output_dir_path / f"sub-{subject_id}_ses-{metadata['NWBFile']['session_id']}_behavior+ecephys.nwb"

    converter.run_conversion(
        metadata=metadata,
        nwbfile_path=nwbfile_path,
        conversion_options=conversion_options,
        overwrite=True,
    )
    return nwbfile_path


def main():
    session_to_nwb(
        data_dir_path="/Volumes/T7/CatalystNeuro/NWB/Shenoy/center_out/2017-01-18",
        output_dir_path="/Volumes/T7/CatalystNeuro/NWB/Shenoy/conversion_nwb",
    )


if __name__ == "__main__":
    main()
