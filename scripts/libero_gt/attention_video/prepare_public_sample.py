"""Extract the first recorded observation of a public LIBERO-Goal demonstration."""
import argparse
import csv
import io
import json
from pathlib import Path

import h5py
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[3]
REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
SOURCE = (f"https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{REVISION}/"
          "libero_goal/put_the_bowl_on_the_stove_demo.hdf5")
SOURCE_BYTES = 509_123_820
BLOCK = 32_768
ID = "libero_goal__put_the_bowl_on_the_stove__public_demo0_frame0"


class RemoteHDF5(io.RawIOBase):
    """Give h5py seekable, cached HTTP ranges while limiting the total transfer to 1 MiB."""

    def __init__(self, session):
        self.session = session
        self.position = 0
        self.blocks = {}

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0, self.position, SOURCE_BYTES)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def readinto(self, buffer):
        size = max(0, min(len(buffer), SOURCE_BYTES - self.position))
        count = 0
        while count < size:
            start = self.position // BLOCK * BLOCK
            if start not in self.blocks:
                if len(self.blocks) >= 32:
                    raise OSError("Single observation exceeded its 1 MiB transfer budget.")
                end = min(start + BLOCK, SOURCE_BYTES) - 1
                with self.session.get(SOURCE, params={"frame_read": start},
                                      headers={"Range": f"bytes={start}-{end}"},
                                      stream=True, timeout=30) as response:
                    span = f"bytes {start}-{end}/{SOURCE_BYTES}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != span:
                        raise OSError("The server did not return the requested byte range.")
                    data = response.raw.read(end - start + 1)
                    if len(data) != end - start + 1:
                        raise OSError("Truncated HDF5 data range.")
                    self.blocks[start] = data
            offset = self.position - start
            piece = self.blocks[start][offset:offset + size - count]
            buffer[count:count + len(piece)] = piece
            self.position += len(piece)
            count += len(piece)
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a new directory")

    with requests.Session() as session:
        reader = RemoteHDF5(session)
        with h5py.File(reader, "r") as source:
            data = source["data"]
            obs = data["demo_0/obs"]
            convention = data.attrs["macros_image_convention"]
            instruction = json.loads(data.attrs["problem_info"])["language_instruction"]
            agent, wrist, position, rotation, fingers = [
                obs[name][0] for name in ("agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "gripper_states")
            ]
            if not np.array_equal(np.r_[position, rotation], obs["ee_states"][0]):
                raise ValueError("Unexpected source end-effector state layout.")
    if (convention != "opengl" or agent.shape != wrist.shape or agent.shape != (128, 128, 3)
            or agent.dtype != np.uint8 or wrist.dtype != np.uint8 or fingers.shape != (2,)):
        raise ValueError("Unexpected source frame or finger-joint layout.")
    angle = np.linalg.norm(rotation)
    quat = np.r_[rotation / angle * np.sin(angle / 2), np.cos(angle / 2)] if angle else np.array([0, 0, 0, 1])

    table = ROOT / "results/libero_gt/gt_all24_5init/gt_table_imagination_main16.csv"
    with table.open() as source:
        row = next(r for r in csv.DictReader(source)
                   if r["original_task"] == "put_the_bowl_on_the_stove" and r["original_instruction"] == instruction)
    args.out.mkdir(parents=True)
    with (args.out / "obs.npz").open("xb") as stream:
        np.savez_compressed(stream, condition_id=np.asarray([ID]), agentview=agent[None], wrist=wrist[None],
                            eef_pos=position[None], eef_quat=quat[None], gripper_qpos=fingers[None])
    with (args.out / "table.csv").open("x", newline="") as stream:
        columns = ["condition_id", "suite", "original_task", "original_instruction", "instruction"]
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerow({k: ID if k == "condition_id" else row[k] for k in columns})
    metadata = {"source_url": SOURCE, "revision": REVISION, "source_demo": "data/demo_0/obs", "frame": 0,
                "condition_id": ID, "raw_camera_convention": convention, "stored_resolution": [128, 128],
                "original_instruction": instruction, "changed_instruction": row["instruction"],
                "range_transfer_bytes": sum(map(len, reader.blocks.values())), "source_hdf5_bytes": SOURCE_BYTES,
                "scope": "Public original-task demonstration. The LIBERO-Pro initial state differs.",
                "image_normalization": "Raw OpenGL RGB from agentview_rgb and eye_in_hand_rgb. Capture rotates and resizes.",
                "proprio": "ee_pos xyz, ee_ori axis-angle converted to xyzw, both original gripper_states joints."}
    with (args.out / "provenance.json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
    print(f"Prepared {ID} in {args.out} ({metadata['range_transfer_bytes']:,} source bytes).")


if __name__ == "__main__":
    main()
