"""Table and figure for the BRACOL (coffee) transfer study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Research/Plant")
RES = ROOT / "results_field"
FIG = ROOT / "paper_final" / "figures"
COL_W = 3.5
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NICE = {"resnet18": "ResNet-18", "convnext_tiny": "ConvNeXt-T"}
STYLE = {"B1_imagenet": dict(color="#d62728", marker="v", ls="--"),
         "B2_pv_backbone": dict(color="#1f77b4", marker="o", ls="-")}
LABEL = {"B1_imagenet": "ImageNet init.", "B2_pv_backbone": "PlantVillage init."}

R = pd.DataFrame([json.loads(l) for l in open(RES / "runs_bracol.jsonl")])
agg = R.groupby(["setting", "model", "n_train"])[["bracol_f1", "bracol_acc"]].agg(["mean", "std"]).mul(100).round(2)
agg.to_csv(RES / "csv" / "bracol.csv")
print(agg.to_string())

fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), sharey=True)
for ax, model in zip(axes, NICE):
    for setting in STYLE:
        sub = R[(R.model == model) & (R.setting == setting)]
        g = sub.groupby("n_train")["bracol_f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, capsize=2, ms=3.5, lw=1.1,
                    label=LABEL[setting], **STYLE[setting])
    ax.set_xscale("log")
    ticks = sorted(R.n_train.unique())
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=6)
    ax.minorticks_off(); ax.grid(linewidth=0.3, alpha=0.5); ax.set_title(NICE[model])
    ax.set_xlabel("coffee training images")
axes[0].set_ylabel("BRACOL test macro-F1 (%)")
axes[0].legend(frameon=False, loc="lower right", fontsize=6)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIG / "fig_bracol.pdf"); fig.savefig(FIG / "fig_bracol.png", dpi=250)
print("saved", FIG / "fig_bracol.pdf")

out = []
for model in NICE:
    for n in sorted(R.n_train.unique()):
        a = R[(R.model == model) & (R.setting == "B1_imagenet") & (R.n_train == n)].bracol_f1.mean() * 100
        b = R[(R.model == model) & (R.setting == "B2_pv_backbone") & (R.n_train == n)].bracol_f1.mean() * 100
        out.append(f"{NICE[model]:12} {n:>4} images: ImageNet init {a:5.2f} | PlantVillage init {b:5.2f} | gain {b-a:+5.2f}")
best = R.loc[R.bracol_acc.idxmax()]
out.append(f"best single run: {best.run_id} -> F1 {best.bracol_f1*100:.2f}, accuracy {best.bracol_acc*100:.2f}")
(RES / "bracol_numbers.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
