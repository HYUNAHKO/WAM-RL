"""Fetch the pinned, minimal LIBERO-Pro task variants and floor-basket dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def materialize(path, url, entry, git_blob):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {path}")
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(entry["size"] + 1)
    if len(data) != entry["size"]:
        raise ValueError(f"Unexpected asset length at {path}")
    if git_blob:
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        expected = entry["sha"]
    else:
        digest, expected = hashlib.sha256(data).hexdigest(), entry["sha256"]
    if digest != expected:
        raise ValueError(f"Asset checksum mismatch at {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-assets", type=Path, required=True, help="directory for the small BDDL/init files"
    )
    parser.add_argument(
        "--sim-root", type=Path, required=True, help="existing pinned LIBERO-Pro checkout"
    )
    args = parser.parse_args()
    if not (args.sim_root / "libero/libero/envs").is_dir():
        parser.error("--sim-root must point to the installed LIBERO-Pro checkout")
    spec = json.loads(Path(__file__).with_name("placement_task_assets.json").read_text())
    base_sim = f"https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/{spec['sim_revision']}"
    base_task = f"https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/{spec['task_revision']}"
    for root, url, files, git_blob in (
        (args.task_assets, base_task, spec["task_files"], False),
        (args.sim_root, base_sim, spec["sim_files"], True),
    ):
        for name, entry in files.items():
            materialize(root / name, f"{url}/{name}", entry, git_blob)
        print(
            f"Verified {len(files)} files, {sum(entry['size'] for entry in files.values()):,} bytes under {root}"
        )


if __name__ == "__main__":
    main()
