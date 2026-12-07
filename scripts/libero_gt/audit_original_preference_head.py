"""Check source parity and the effect of a trained output head on an archived native decision."""

import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--include-multi",
        action="store_true",
        help="Check a second registered head on the same observation.",
    )
    args = parser.parse_args()
    with np.load(args.episode, allow_pickle=False) as z:
        if str(z["model_kind"]) != "original" or str(z["arm"]) != "native":
            raise ValueError("Supply an original native episode as the archived reference.")
        req = dict(
            rgb=z["replan_rgb"][0],
            state=z["replan_state"][0],
            text=str(z["instruction"]),
            mode="original",
            seed=int(z["seed"]),
            release_schedule=True,
        )
        expected = z["predicted_chunks"][0]
    names = ["reference", "trained"]
    if args.include_multi:
        names.append("multi")
    names.append("reference")
    replies = []
    with Client(("127.0.0.1", args.port), authkey=b"imag") as connection:
        for name in names:
            connection.send(dict(req, preference_head=name))
            reply = connection.recv()
            if "error" in reply:
                raise RuntimeError(reply["error"])
            if (
                reply.get("model_kind") != "original"
                or reply.get("active_action_head") != name
                or bool(reply.get("action_head_sha256")) != (name != "reference")
            ):
                raise ValueError("Model did not confirm the selected native or DPO policy.")
            replies.append(reply)
    base, trained, restored = (replies[i]["action"] for i in (0, 1, -1))
    if not np.array_equal(expected, base) or not np.array_equal(expected, restored):
        raise ValueError("Restoring the released projection failed native 32×7 action parity.")
    evidence = dict(
        archived_episode_sha256=hashlib.sha256(args.episode.read_bytes()).hexdigest(),
        native_exact_before_and_after=True,
        action_head_sha256=replies[1]["action_head_sha256"],
        max_abs_change=float(np.abs(trained - base).max()),
        first10_max_abs_xyz=float(np.abs(trained[:10, :3] - base[:10, :3]).max()),
        native_all32_sha256=hashlib.sha256(base.tobytes()).hexdigest(),
        trained_all32_sha256=hashlib.sha256(trained.tobytes()).hexdigest(),
    )
    if args.include_multi:
        multi = replies[2]["action"]
        evidence.update(
            multi_action_head_sha256=replies[2]["action_head_sha256"],
            multi_max_abs_change=float(np.abs(multi - base).max()),
            multi_first10_max_abs_xyz=float(np.abs(multi[:10, :3] - base[:10, :3]).max()),
            multi_all32_sha256=hashlib.sha256(multi.tobytes()).hexdigest(),
        )
    with args.out.open("x") as stream:
        json.dump(evidence, stream, indent=2)
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    main()
