"""Ablation figure for the deck (slide 14): instructed object touched first, of 20 held-out episodes, per condition."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 22, "axes.spines.top": False, "axes.spines.right": False})
conds = ["Plate onto\nthe stove", "Plate onto\nthe cabinet", "Push the\ncream cheese", "Cream cheese\nonto the rack", "Wine bottle\nonto the plate", "Wine bottle\ninto the bowl"]
rows = [("Original model", [0, 0, 4, 4, 20, 20], "#8A8F98"), ("RWR without exploration", [0, 0, 11, 19, 20, 20], "#F4A261"),
        ("Exploration, no reward filter", [4, 19, 17, 19, 20, 20], "#7FA3E0"), ("RWR: exploration + reward", [17, 20, 17, 19, 20, 20], "#1F4899")]
fig, ax = plt.subplots(figsize=(15, 7.4))
x, w = np.arange(len(conds)), 0.2
for i, (n, v, c) in enumerate(rows):
    b = ax.bar(x + (i - 1.5) * w, v, w, label=n, color=c)
    for r in b:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, str(int(r.get_height())), ha="center", fontsize=17)
ax.axvspan(-0.5, 1.5, color="#FDE8E8", alpha=0.6, zorder=0)
ax.text(0.5, 24.6, "no rewarded on-policy rollout", ha="center", fontsize=18, color="#C0392B")
ax.set_xlim(-0.5, 5.5); ax.set_ylim(0, 31); ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=18)
ax.set_ylabel("Instructed object touched first\n(of 20 held-out episodes)")
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=17)
fig.savefig(sys.argv[1], dpi=100, facecolor="white", bbox_inches="tight")
