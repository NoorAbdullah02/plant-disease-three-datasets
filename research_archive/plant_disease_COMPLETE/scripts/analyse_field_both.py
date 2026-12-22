"""Combined figure and numbers for the two field fine-tuning studies (PlantDoc, Plant Pathology 2020).

Writes paper_final/figures/fig_field_finetune.pdf (2x2 panels) and
results_field/paper_numbers_both.txt.
"""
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
STYLE = {"field_only": dict(color="#d62728", marker="v", ls="--"),
         "pv_then_field": dict(color="#1f77b4", marker="o", ls="-")}

D = pd.DataFrame([json.loads(l) for l in open(RES / "runs_field.jsonl")])
P = pd.DataFrame([json.loads(l) for l in open(RES / "runs_pp2020.jsonl")])
D["kind"] = D.setting.str.replace("E1_zeroshot", "zeroshot").str.replace("E2_", "").str.replace("E3_", "")
P["kind"] = P.setting.str.replace("F1_zeroshot", "zeroshot").str.replace("F2_", "").str.replace("F3_", "")
D["score"], P["score"] = D.pd_f1, P.pp_f1
DATASETS = [("PlantDoc", D), ("Plant Pathology 2020", P)]

fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.05), sharex=False)
for r, (dname, R) in enumerate(DATASETS):
    for c, model in enumerate(NICE):
        ax = axes[r, c]
        zs = R[(R.model == model) & (R.kind == "zeroshot")]
        ax.axhline(zs.score.mean() * 100, color="gray", ls=":", lw=1)
        for kind in ["field_only", "pv_then_field"]:
            sub = R[(R.model == model) & (R.kind == kind)]
            g = sub.groupby("n_field_train")["score"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, capsize=1.8, ms=3, lw=1,
                        label={"field_only": "ImageNet init.", "pv_then_field": "PlantVillage init."}[kind],
                        **STYLE[kind])
        ax.set_xscale("log")
        ticks = sorted(R[R.kind != "zeroshot"].n_field_train.unique())
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=5.8)
        ax.minorticks_off(); ax.grid(linewidth=0.3, alpha=0.5)
        ax.set_ylim(0, 105)
        if r == 0:
            ax.set_title(NICE[model], fontsize=8)
        if c == 0:
            ax.set_ylabel(f"{dname}\nmacro-F1 (%)", fontsize=7)
        if r == 1:
            ax.set_xlabel("field training images", fontsize=7)
axes[0, 0].text(0.04, 30, "no field data", fontsize=5.6, color="gray", transform=axes[0, 0].get_yaxis_transform())
axes[0, 1].legend(frameon=False, loc="lower right", fontsize=5.8, handlelength=1.6)
fig.tight_layout(h_pad=0.8, w_pad=0.6)
fig.savefig(FIG / "fig_field_finetune.pdf"); fig.savefig(FIG / "fig_field_finetune.png", dpi=250)
print("saved", FIG / "fig_field_finetune.pdf")

out = []
for dname, R in DATASETS:
    for model in NICE:
        z = R[(R.model == model) & (R.kind == "zeroshot")].score.mean() * 100
        small_f = R[(R.model == model) & (R.kind == "field_only") & (R.frac == 0.10)]
        small_p = R[(R.model == model) & (R.kind == "pv_then_field") & (R.frac == 0.10)]
        full_f = R[(R.model == model) & (R.kind == "field_only") & (R.frac == 1.0)]
        full_p = R[(R.model == model) & (R.kind == "pv_then_field") & (R.frac == 1.0)]
        out.append(f"{dname} / {NICE[model]}: zero-shot {z:.1f} | "
                   f"{int(small_p.n_field_train.iloc[0])} imgs: PV-init {small_p.score.mean()*100:.1f} "
                   f"vs IN-init {small_f.score.mean()*100:.1f} (gain from PV pre-training "
                   f"{(small_p.score.mean()-small_f.score.mean())*100:+.1f}) | "
                   f"full ({int(full_p.n_field_train.iloc[0])}): PV-init {full_p.score.mean()*100:.1f} "
                   f"vs IN-init {full_f.score.mean()*100:.1f} | "
                   f"PV test F1 after full fine-tuning {full_p.pv_f1.mean()*100:.1f}")
(RES / "paper_numbers_both.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
