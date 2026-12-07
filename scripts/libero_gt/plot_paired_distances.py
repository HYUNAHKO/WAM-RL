"""Show observed absolute and paired goal distances on the ten held-out plate starts."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


def draw(rows, path, ko):
    by_arm = [{int(r["init"]): r for r in rows if r["arm"] == arm} for arm in ("V", "F")]
    ids = np.arange(20, 30)
    y = np.arange(len(ids))[::-1]
    if any(sorted(records) != ids.tolist() for records in by_arm):
        raise ValueError("Every start from 20 through 29 must have one V and one F trace.")

    def read(key):
        return np.array([[float(arm[i][key]) for i in ids] for arm in by_arm])

    initial = read("initial_cm")
    if not np.array_equal(*initial):
        raise ValueError("Pairs have different initial distances")

    fig, axes = plt.subplots(1, 2, figsize=(11.7, 6.5), dpi=145, sharey=True)
    absolute, delta = axes
    absolute.scatter(initial[0], y, color="#3e4851", marker="|", s=115, linewidths=1.8, zorder=4)
    quantities = [
        ("nearest_cm", 0.19, "#267797", "o", "최단" if ko else "Nearest"),
        ("final_cm", -0.19, "#b74728", "D", "종료" if ko else "Final"),
    ]
    largest = 0
    for key, offset, color, shape, _ in quantities:
        baseline, candidate = read(key)
        yy = y + offset
        absolute.hlines(yy, baseline, candidate, color=color, alpha=0.43, lw=1.6)
        # Larger open symbols keep the shared outline visible when V == F.
        absolute.scatter(
            baseline, yy, marker=shape, s=70, facecolors="white", edgecolors=color, linewidths=1.4, zorder=5
        )
        absolute.scatter(candidate, yy, marker=shape, s=21, color=color, linewidths=0.7, zorder=6)
        difference = baseline - candidate
        largest = max(largest, abs(difference).max())
        delta.hlines(yy, 0, difference, color=color, alpha=0.51, lw=1.7)
        delta.scatter(difference, yy, color=color, marker=shape, s=32, zorder=5)
    lim = max(largest * 1.12, 0.2)
    delta.set_xlim(-lim, lim)
    delta.axvline(0, color="#4d565c", lw=1.1)
    for ax in axes:
        ax.set_yticks(y, ids)
        ax.set_ylim(-0.69, len(ids) - 0.31)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="x", color="#c7ced1", alpha=0.7, lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#738089")
        ax.tick_params(length=0, axis="y")
    absolute.set_ylabel("초기 상태 번호" if ko else "Initial state ID")
    absolute.set_title(
        "실제 접시 중심 → 화구 중심" if ko else "Actual plate center to burner center",
        loc="left",
        fontsize=14,
    )
    delta.set_title(
        "같은 상태에서의 거리 차이" if ko else "Difference on the same start", loc="left", fontsize=14
    )
    absolute.set_xlabel("수평거리 (cm)" if ko else "Horizontal distance (cm)")
    delta.set_xlabel("기존 V − 새 후보 F (cm)" if ko else "Reference V minus candidate F (cm)")
    fig.text(
        0.074,
        0.937,
        (
            "새 초기 상태 열 개에서 접시가 더 가까워졌나?"
            if ko
            else "Did the plate get closer on ten new starts?"
        ),
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.074,
        0.879,
        (
            "왼쪽은 측정한 거리다. 오른쪽에서 양수는 새 후보 F가 더 가까웠음을 뜻한다."
            if ko
            else "Left: measured distances. Right: positive differences mean the new policy F was closer."
        ),
        fontsize=11.5,
        color="#364650",
    )
    handles = [
        Line2D(
            [],
            [],
            color="#3e4851",
            ls="",
            marker="|",
            markersize=12,
            label="공통 초기" if ko else "Shared start",
        )
    ]
    for _, _, color, shape, name in quantities:
        for arm, filled in [("V", False), ("F", True)]:
            handles.append(
                Line2D(
                    [],
                    [],
                    ls="",
                    marker=shape,
                    markersize=7,
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color,
                    label=f"{arm} {name}",
                )
            )
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.092, right=0.966, bottom=0.17, top=0.78, wspace=0.24)
    fig.savefig(path, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.out / f"paired_distances_{lang}.png" for lang in ("ko", "en")]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError(paths)
    fontManager.addfont(args.font)
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=args.font).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    with args.episodes.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["stage"] == "heldout"]
    if len(rows) != 20:
        raise ValueError("Expected exactly ten held-out pairs.")
    args.out.mkdir(parents=True, exist_ok=True)
    for ko, path in zip((True, False), paths):
        draw(rows, path, ko)


if __name__ == "__main__":
    main()
