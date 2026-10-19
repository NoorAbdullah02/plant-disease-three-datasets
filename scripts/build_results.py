"""Rebuilds csv/ and figures/ from the run logs.

    python scripts/build_results.py

Reads logs/*.jsonl and writes the aggregated tables and the figures used in the notebook.
Figures that show example images need the datasets; they are skipped if those are missing.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
LOGS, CSV, FIG = REPO / "logs", REPO / "csv", REPO / "figures"
CSV.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

COL_W, TEXT_W = 3.5, 7.16
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
NICE = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenetv3_large_100": "MobileNetV3-L",
        "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "vit_small_patch16_224": "ViT-S/16"}
ORDER = list(NICE)
COLORS = dict(zip(ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]))
MARK = dict(zip(ORDER, ["o", "s", "^", "v", "D", "P"]))
STYLE = {"imagenet": dict(color="#d62728", marker="v", ls="--"),
         "plantvillage": dict(color="#1f77b4", marker="o", ls="-")}

load = lambda name: pd.DataFrame([json.loads(l) for l in open(LOGS / name)])
MAIN = load("runs_main_study.jsonl")
ABLX = load("runs_ablation_extended.jsonl")
PP = load("runs_pp2020.jsonl")
BR = load("runs_bracol.jsonl")
JNT = load("runs_joint_all.jsonl")
print(f"runs: main {len(MAIN)} | ablation {len(ABLX)} | pp2020 {len(PP)} | bracol {len(BR)} | joint {len(JNT)}")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig); print("figure:", name)


# ---------------------------------------------------------------- tables
C = MAIN[MAIN.part == "CMP"]
rows = []
for m in ORDER:
    s = C[C.model == m]
    rows.append(dict(model=NICE[m], pv_acc=s.test_acc.mean() * 100, pv_acc_std=s.test_acc.std() * 100,
                     pv_prec=s.test_prec.mean() * 100, pv_rec=s.test_rec.mean() * 100,
                     pv_f1=s.test_f1.mean() * 100, pv_f1_std=s.test_f1.std() * 100,
                     pp_acc=s.PlantPath2020_acc.mean() * 100, pp_acc_std=s.PlantPath2020_acc.std() * 100,
                     pp_f1=s.PlantPath2020_f1.mean() * 100, pp_f1_std=s.PlantPath2020_f1.std() * 100))
pd.DataFrame(rows).round(2).to_csv(CSV / "architectures_pv_and_pp2020.csv", index=False)

A, CVX, LONG = MAIN[MAIN.part == "ABL"], ABLX[ABLX.tag == "convnext"], ABLX[ABLX.tag == "long"]
abl = []
for aid in sorted(A.ablation.unique()):
    r, c = A[A.ablation == aid], CVX[CVX.ablation == aid]
    abl.append(dict(ablation=aid, setting=r.name.iloc[0],
                    r18_pv=r.pv_color_f1.mean() * 100, r18_pv_std=r.pv_color_f1.std() * 100,
                    r18_seg=r.pv_segmented_f1.mean() * 100, r18_pp=r.PlantPath2020_f1.mean() * 100,
                    cvx_pv=c.pv_color_f1.mean() * 100, cvx_pv_std=c.pv_color_f1.std() * 100,
                    cvx_seg=c.pv_segmented_f1.mean() * 100, cvx_pp=c.PlantPath2020_f1.mean() * 100))
pd.DataFrame(abl).round(2).to_csv(CSV / "ablation_two_architectures.csv", index=False)
pd.DataFrame([dict(ablation=a, epochs15=A[A.ablation == a].pv_color_f1.mean() * 100,
                   epochs30=LONG[LONG.ablation == a].pv_color_f1.mean() * 100,
                   best_epochs_30=list(LONG[LONG.ablation == a].best_epoch))
              for a in ["A0", "A1"]]).round(2).to_csv(CSV / "ablation_long_schedule.csv", index=False)

D = MAIN[MAIN.part == "DS"]
ds = D.groupby(["model", "frac"]).agg(n=("n_train", "first"), pv=("test_f1", "mean"), pv_std=("test_f1", "std"),
                                      pp=("PlantPath2020_f1", "mean"), pp_std=("PlantPath2020_f1", "std")).reset_index()
for c in ["pv", "pv_std", "pp", "pp_std"]:
    ds[c] = (ds[c] * 100).round(2)
ds["model"] = ds.model.map(NICE)
ds.to_csv(CSV / "training_set_size.csv", index=False)

pp = PP.groupby(["model", "setting", "n_field_train"]).agg(f1=("pp_f1", "mean"), f1_std=("pp_f1", "std"),
                                                           acc=("pp_acc", "mean"), pv_after=("pv_f1", "mean")).reset_index()
for c in ["f1", "f1_std", "acc", "pv_after"]:
    pp[c] = (pp[c] * 100).round(2)
pp["model"] = pp.model.map(NICE)
pp.to_csv(CSV / "finetune_pp2020.csv", index=False)

br = BR.groupby(["model", "setting", "n_train"]).agg(f1=("bracol_f1", "mean"), f1_std=("bracol_f1", "std"),
                                                     acc=("bracol_acc", "mean"), acc_std=("bracol_acc", "std")).reset_index()
for c in ["f1", "f1_std", "acc", "acc_std"]:
    br[c] = (br[c] * 100).round(2)
br["model"] = br.model.map(NICE)
br.to_csv(CSV / "finetune_bracol_coffee.csv", index=False)

j = JNT[["run_id", "seed", "pv_f1", "pv_acc", "pp_f1", "pp_acc", "br_f1", "br_acc"]].copy()
for c in j.columns:
    if c.endswith(("_f1", "_acc")):
        j[c] = (j[c] * 100).round(2)
j.to_csv(CSV / "joint_all_three_datasets.csv", index=False)
print("csv tables written:", len(list(CSV.glob('*.csv'))))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
for ax, (col, t) in zip(axes, [("test_f1", "PlantVillage test"), ("PlantPath2020_f1", "Plant Pathology 2020")]):
    for m in ["resnet18", "efficientnet_b0"]:
        g = D[D.model == m].groupby("frac")[col].agg(["mean", "std"])
        ax.errorbar(g.index * 100, g["mean"] * 100, yerr=g["std"] * 100, marker=MARK[m], ms=3.5, lw=1.1,
                    capsize=2, color=COLORS[m], label=NICE[m])
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 80]); ax.set_xticklabels(["5", "10", "20", "50", "80"], fontsize=6.5)
    ax.minorticks_off(); ax.set_title(t, fontsize=7.5); ax.set_xlabel("training data (%)"); ax.grid(linewidth=0.3, alpha=0.5)
axes[0].set_ylabel("Macro-F1 (%)"); axes[0].legend(frameon=False, loc="lower right", fontsize=6)
fig.tight_layout(w_pad=0.8); save(fig, "training_set_size")

fig, axes = plt.subplots(1, 2, figsize=(TEXT_W * 0.9, 2.0), sharey=True)
ids = [f"A{i}" for i in range(1, 10)]
for ax, (df_, t) in zip(axes, [(A, "ResNet-18"), (CVX, "ConvNeXt-T")]):
    base = {c: df_[df_.ablation == "A0"][c].mean() * 100 for c in ["pv_color_f1", "pv_segmented_f1", "PlantPath2020_f1"]}
    w = 0.26
    for k, (c, lbl, col) in enumerate([("pv_color_f1", "PV-color", "#4c72b0"), ("pv_segmented_f1", "PV-segm.", "#8172b2"),
                                       ("PlantPath2020_f1", "Plant Path. 2020", "#55a868")]):
        vals = [df_[df_.ablation == a][c].mean() * 100 - base[c] for a in ids]
        errs = [df_[df_.ablation == a][c].std() * 100 for a in ids]
        ax.bar(np.arange(9) + (k - 1) * w, vals, w, yerr=errs, capsize=1.5, color=col, label=lbl,
               edgecolor="black", linewidth=0.3, error_kw={"lw": 0.6})
    ax.axhline(0, color="black", lw=0.6); ax.set_xticks(range(9)); ax.set_xticklabels(ids, fontsize=6.5)
    ax.set_title(t, fontsize=8); ax.grid(axis="y", linewidth=0.3, alpha=0.5)
axes[0].set_ylabel(r"$\Delta$ macro-F1 vs. A0"); axes[1].legend(frameon=False, ncol=3, fontsize=6, loc="lower center")
fig.tight_layout(w_pad=0.8); save(fig, "ablation_deltas_two_architectures")

PP2 = PP.copy(); BR2 = BR.copy()
PP2["kind"] = PP2.setting.str.replace("F1_zeroshot", "zeroshot").str.replace("F2_field_only", "imagenet").str.replace("F3_pv_then_field", "plantvillage")
PP2["score"], PP2["n"] = PP2.pp_f1, PP2.n_field_train
BR2["kind"] = BR2.setting.str.replace("B1_imagenet", "imagenet").str.replace("B2_pv_backbone", "plantvillage")
BR2["score"], BR2["n"] = BR2.bracol_f1, BR2.n_train
fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.0))
for r, (dname, R) in enumerate([("Plant Path. 2020", PP2), ("BRACOL (coffee)", BR2)]):
    for c, model in enumerate(["resnet18", "convnext_tiny"]):
        ax = axes[r, c]
        zs = R[(R.model == model) & (R.kind == "zeroshot")]
        if len(zs):
            ax.axhline(zs.score.mean() * 100, color="gray", ls=":", lw=1)
        for kind in ["imagenet", "plantvillage"]:
            sub = R[(R.model == model) & (R.kind == kind)]
            if not len(sub):
                continue
            g = sub.groupby("n")["score"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, capsize=1.8, ms=3, lw=1,
                        label={"imagenet": "ImageNet init.", "plantvillage": "PlantVillage init."}[kind], **STYLE[kind])
        ax.set_xscale("log"); ticks = sorted(R[R.kind != "zeroshot"].n.unique())
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=5.8)
        ax.minorticks_off(); ax.grid(linewidth=0.3, alpha=0.5); ax.set_ylim(0, 105)
        if r == 0:
            ax.set_title(NICE[model], fontsize=8)
        if c == 0:
            ax.set_ylabel(f"{dname}\nmacro-F1 (%)", fontsize=7)
        if r == 1:
            ax.set_xlabel("target training images", fontsize=7)
axes[0, 0].text(0.04, 45, "no target data", fontsize=5.6, color="gray", transform=axes[0, 0].get_yaxis_transform())
axes[0, 1].legend(frameon=False, loc="lower right", fontsize=5.8, handlelength=1.6)
fig.tight_layout(h_pad=0.8, w_pad=0.6); save(fig, "fig_finetune_pp_bracol")

fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6))
for m in ORDER:
    hh = list(MAIN[(MAIN.part == "CMP") & (MAIN.model == m)]["hist"])
    loss = np.array([[h["train_loss"] for h in x] for x in hh])
    f1 = np.array([[h["val_f1"] for h in x] for x in hh]) * 100
    ep = np.arange(1, loss.shape[1] + 1)
    axes[0].plot(ep, loss.mean(0), color=COLORS[m], lw=1, label=NICE[m])
    axes[1].plot(ep, f1.mean(0), color=COLORS[m], lw=1)
    axes[1].fill_between(ep, f1.mean(0) - f1.std(0), f1.mean(0) + f1.std(0), color=COLORS[m], alpha=0.15, lw=0)
axes[0].set_yscale("log"); axes[0].set_ylabel("training loss"); axes[1].set_ylabel("val. macro-F1 (%)")
axes[1].set_ylim(90, 100)
for ax in axes:
    ax.set_xlabel("epoch"); ax.set_xticks([1, 5, 10, 15]); ax.grid(linewidth=0.3, alpha=0.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=5.8,
           bbox_to_anchor=(0.53, 1.13), handlelength=1.4, columnspacing=0.8)
fig.tight_layout(w_pad=0.8); save(fig, "fig_training_curves")
print("done")
