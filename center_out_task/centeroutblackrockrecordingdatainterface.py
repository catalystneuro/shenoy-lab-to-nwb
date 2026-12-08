from pathlib import Path

import numpy as np
from neuroconv.datainterfaces import BlackrockRecordingInterface

# Array names are the names of the folders that hold each array's recordings. Array 1 (M1) is electrode rows
# 0-95 and the rig's spikeRaster; array 2 (PMd) is electrode rows 96-191 and the rig's spikeRaster2.
ARRAYS = dict(
    M1=dict(group=1, region="M1 Motor Cortex"),
    PMd=dict(group=2, region="Pre-Motor Cortex, dorsal"),
)


class CenterOutBlackrockRecordingInterface(BlackrockRecordingInterface):
    """One 2 kHz recording file (.ns3) of one array."""

    def __init__(self, file_path: Path, array_name: str, segment: int, es_key: str = "ElectricalSeries"):
        file_path = Path(file_path)
        super().__init__(file_path=file_path, es_key=es_key)
        self.array_name = array_name
        self.segment = segment
        self._region = ARRAYS[array_name]["region"]
        group = ARRAYS[array_name]["group"]
        if group == 2:
            self.recording_extractor._main_ids = np.array(
                [str(int(i) + 96) for i in self.recording_extractor._main_ids]
            )
        self.recording_extractor.set_channel_groups([group] * 96)
        self.recording_extractor.set_property("brain_area", [self._region] * 96)
        self.recording_extractor.set_property(
            "channel_name", [f"chan{i}" for i in self.recording_extractor.channel_ids]
        )
        # how this file was placed on the clock of the trials; set by the converter
        self.alignment_description = ""

    def get_metadata(self, *, use_new_metadata_format: bool = False):
        # this interface writes its metadata in neuroconv's list-based format
        metadata = super().get_metadata(use_new_metadata_format=False)

        es_key = self.es_key
        metadata["Ecephys"][es_key]["name"] = f"{self.array_name}_{self.segment}"
        metadata["Ecephys"][es_key]["description"] = (
            f"LFP signal for array {self.array_name}, recording file {self.segment}, sampled at a nominal 2 kHz. "
            f"Each array was recorded by its own Blackrock Cerebus system, with its own clock. "
            f"{self.alignment_description}"
        ).strip()
        metadata["Ecephys"]["Device"] = [
            dict(
                name="Utah Array(PMd)",
                description="96 channel utah array",
                manufacturer="BlackRock Microsystems",
            ),
            dict(
                name="Utah Array(M1)",
                description="96 channel utah array",
                manufacturer="BlackRock Microsystems",
            ),
        ]
        metadata["Ecephys"]["ElectrodeGroup"] = [
            dict(
                name="1",
                description="array corresponding to device implanted at M1",
                location="M1 in Motor Cortex, left hemisphere",
                device="Utah Array(M1)",
            ),
            dict(
                name="2",
                description="array corresponding to device implanted at PMd",
                location="Caudal, dorsal Pre-motor cortex, Left hemisphere",
                device="Utah Array(PMd)",
            ),
        ]
        return metadata
