"""Shared camera/task metadata and a LeRobot observation for policy warm-up."""

import io
import os
from pathlib import Path

import numpy as np
from openpi_client.image_tools import resize_with_pad
from PIL import Image

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
TASK = (
    "Pick up the glue stick with the left gripper, hand it over to the right gripper, and place it back on the table."
)


def recorded_observation(dataset_root=None):
    import pyarrow.parquet as pq

    home = Path(
        os.environ.get(
            "HF_LEROBOT_HOME", str(Path(__file__).resolve().parents[3] / "glue-stick-handover-dataset/lerobot")
        )
    )
    root = Path(dataset_root) if dataset_root else home / "Corazon123456/glue_stick_handover_50_v1"
    files = sorted(root.glob("data/chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError("Missing warm-up LeRobot data: " + str(root))
    columns = ["observation.state", *["observation.images." + c for c in CAMERAS]]
    row = pq.ParquetFile(files[0]).read_row_group(0, columns=columns).slice(0, 1).to_pylist()[0]
    images = {}
    for camera in CAMERAS:
        value = row["observation.images." + camera]
        with Image.open(io.BytesIO(value["bytes"])) as image:
            images[camera] = resize_with_pad(np.asarray(image.convert("RGB")), 224, 224).transpose(2, 0, 1)
    return {"state": np.asarray(row["observation.state"], dtype=np.float32), "images": images, "prompt": TASK}
