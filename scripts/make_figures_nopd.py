"""Figures for the version of the paper that does not use PlantDoc."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path("/Research/Plant"); RES = ROOT / "results_field"; FIG = ROOT / "paper_final" / "figures"
PV_COLOR = ROOT / "archive(1)" / "plantvillage dataset" / "color"; PP2020 = ROOT / "plant-pathology-2020-fgvc7"
COL_W = 3.5
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
NICE = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenetv3_large_100": "MobileNetV3-L",
        "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "vit_small_patch16_224": "ViT-S/16"}
ORDER = list(NICE)
COLORS = dict(zip(ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]))
MARK = dict(zip(ORDER, ["o", "s", "^", "v", "D", "P"]))

def load_rgb(p, size=224):
    im = Image.open(p); im.draft("RGB", (size*2, size*2))
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), np.uint8)

# ---------- Fig. 1: lab vs orchard
cross = pd.read_csv(ROOT / "results/csv/cross_dataset.csv").set_index("model")
pv_img = sorted((PV_COLOR / "Apple___Apple_scab").iterdir())[5]
lab = pd.read_csv(PP2020 / "train.csv")
pp_img = PP2020 / "images" / f"{lab[lab.scab == 1].image_id.iloc[3]}.jpg"
fig = plt.figure(figsize=(COL_W, 2.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.08)
for j, (p, t) in enumerate([(pv_img, "PlantVillage (lab)"), (pp_img, "Plant Pathology 2020 (orchard)")]):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(load_rgb(p)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4)
    ax.set_title(t, fontsize=6.8, pad=2)
fig.text(0.5, 0.52, "both images: apple scab", ha="center", fontsize=6.5, style="italic")
ax = fig.add_subplot(gs[1, :])
cols = [("test_f1_mean", "PlantVillage test"), ("PlantPath2020_f1_mean", "Plant Pathology 2020")]
x = np.arange(len(cols))
for k, m in enumerate(ORDER):
    ax.scatter(x + (k - 2.5) * 0.07, [cross.loc[m, c] * 100 for c, _ in cols], s=15, marker=MARK[m],
               color=COLORS[m], label=NICE[m], zorder=3, edgecolor="black", linewidth=0.3)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in cols]); ax.set_xlim(-0.45, 1.45)
ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)"); ax.grid(axis="y", linewidth=0.3, alpha=0.5)
ax.legend(ncol=3, frameon=False, fontsize=5.6, loc="center", bbox_to_anchor=(0.5, 0.17),
          handletextpad=0.2, columnspacing=0.6, labelspacing=0.25)
fig.savefig(FIG / "fig1_lab_vs_orchard.pdf"); fig.savefig(FIG / "fig1_lab_vs_orchard.png", dpi=250)
plt.close(fig); print("saved fig1_lab_vs_orchard")

# ---------- Fig: fine-tuning curves, Plant Pathology 2020 (top) and coffee (bottom)
P = pd.DataFrame([json.loads(l) for l in open(RES / "runs_pp2020.jsonl")])
B = pd.DataFrame([json.loads(l) for l in open(RES / "runs_bracol.jsonl")])
P["kind"] = P.setting.str.replace("F1_zeroshot", "zeroshot").str.replace("F2_", "").str.replace("F3_", "")
P["score"] = P.pp_f1
B["kind"] = B.setting.str.replace("B1_imagenet", "field_only").str.replace("B2_pv_backbone", "pv_then_field")
B["score"], B["n_field_train"] = B.bracol_f1, B.n_train
STYLE = {"field_only": dict(color="#d62728", marker="v", ls="--"),
         "pv_then_field": dict(color="#1f77b4", marker="o", ls="-")}
LBL = {"field_only": "ImageNet init.", "pv_then_field": "PlantVillage init."}
fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.0))
for r, (dname, R) in enumerate([("Plant Path. 2020", P), ("BRACOL (coffee)", B)]):
    for c, model in enumerate(["resnet18", "convnext_tiny"]):
        ax = axes[r, c]
        zs = R[(R.model == model) & (R.kind == "zeroshot")]
        if len(zs): ax.axhline(zs.score.mean() * 100, color="gray", ls=":", lw=1)
        for kind in STYLE:
            sub = R[(R.model == model) & (R.kind == kind)]
            if not len(sub): continue
            g = sub.groupby("n_field_train")["score"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, capsize=1.8, ms=3, lw=1,
                        label=LBL[kind], **STYLE[kind])
        ax.set_xscale("log"); ticks = sorted(R[R.kind != "zeroshot"].n_field_train.unique())
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=5.8)
        ax.minorticks_off(); ax.grid(linewidth=0.3, alpha=0.5); ax.set_ylim(0, 105)
        if r == 0: ax.set_title(NICE[model], fontsize=8)
        if c == 0: ax.set_ylabel(f"{dname}\nmacro-F1 (%)", fontsize=7)
        if r == 1: ax.set_xlabel("target training images", fontsize=7)
axes[0, 0].text(0.04, 45, "no target data", fontsize=5.6, color="gray", transform=axes[0, 0].get_yaxis_transform())
axes[0, 1].legend(frameon=False, loc="lower right", fontsize=5.8, handlelength=1.6)
fig.tight_layout(h_pad=0.8, w_pad=0.6)
fig.savefig(FIG / "fig_finetune_pp_bracol.pdf"); fig.savefig(FIG / "fig_finetune_pp_bracol.png", dpi=250)
plt.close(fig); print("saved fig_finetune_pp_bracol")
