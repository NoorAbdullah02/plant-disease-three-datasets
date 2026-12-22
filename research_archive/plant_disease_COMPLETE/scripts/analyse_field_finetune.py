"""Turns results_field/runs_field.jsonl into the table, figure and numbers for the paper.

Run after (or during) experiment_field_finetune.py:
    python analyse_field_finetune.py
Writes:
    results_field/csv/field_finetune.csv        aggregated results
    results_field/tables/field_finetune.tex     LaTeX table for the paper
    paper_final/figures/fig_field_finetune.pdf  figure for the paper
    results_field/paper_numbers.txt             the sentences/numbers to quote in the text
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
(RES / "tables").mkdir(parents=True, exist_ok=True)
(RES / "csv").mkdir(parents=True, exist_ok=True)

COL_W, TEXT_W = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NICE = {"resnet18": "ResNet-18", "convnext_tiny": "ConvNeXt-T"}
SET_NICE = {"E1_zeroshot": "PlantVillage only (zero-shot)",
            "E2_field_only": "ImageNet $\\rightarrow$ PlantDoc",
            "E3_pv_then_field": "ImageNet $\\rightarrow$ PV $\\rightarrow$ PlantDoc"}
STYLE = {"E2_field_only": dict(color="#d62728", marker="v", ls="--"),
         "E3_pv_then_field": dict(color="#1f77b4", marker="o", ls="-")}

R = pd.DataFrame([json.loads(l) for l in open(RES / "runs_field.jsonl")])
print(f"{len(R)} runs: " + ", ".join(f"{k}={v}" for k, v in R.setting.value_counts().items()))

metrics = ["pd_f1", "pd_acc", "pdclean_f1", "pv_f1"]
agg = R.groupby(["setting", "model", "frac"])[metrics].agg(["mean", "std"]).round(4)
agg.to_csv(RES / "csv" / "field_finetune.csv")
print(agg.to_string())


def cell(sub, col):
    if len(sub) == 0:
        return "--"
    m, s = sub[col].mean() * 100, sub[col].std() * 100
    return f"{m:.1f}$\\pm${0.0 if np.isnan(s) else s:.1f}"


# ---------------------------------------------------------------- LaTeX table
lines = [r"\begin{table}[t]",
         r"\caption{Fine-tuning on field data. All models are tested on the official PlantDoc test split "
         r"(252 images; 239 after removing images that also occur in the PlantDoc training split). "
         r"Macro-F1 in \%, mean $\pm$ std over three seeds. PV: PlantVillage test set after fine-tuning.}",
         r"\label{tab:field}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{@{}llrccc@{}}", r"\toprule",
         r"Model & Training & Field img. & PlantDoc & PlantDoc$_{\text{clean}}$ & PV \\", r"\midrule"]
for model in [m for m in NICE if m in set(R.model)]:
    first = True
    for setting in ["E1_zeroshot", "E2_field_only", "E3_pv_then_field"]:
        for frac in sorted(R[R.setting == setting].frac.unique()):
            if frac not in (0.0, 0.10, 1.00):      # the full curve is in the figure
                continue
            sub = R[(R.model == model) & (R.setting == setting) & (R.frac == frac)]
            if len(sub) == 0:
                continue
            name = NICE[model] if first else ""
            first = False
            label = SET_NICE[setting] + ("" if setting == "E1_zeroshot" else f" ({int(frac * 100)}\\%)")
            lines.append(f"{name} & {label} & {int(sub.n_field_train.iloc[0]):,} & "
                         f"{cell(sub, 'pd_f1')} & {cell(sub, 'pdclean_f1')} & {cell(sub, 'pv_f1')} \\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}}", r"\end{table}"]
(RES / "tables" / "field_finetune.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.1), sharey=True)
for ax, model in zip(axes, [m for m in NICE if m in set(R.model)]):
    zs = R[(R.model == model) & (R.setting == "E1_zeroshot")]
    if len(zs):
        ax.axhline(zs.pd_f1.mean() * 100, color="gray", ls=":", lw=1)
        ax.text(0.03, zs.pd_f1.mean() * 100 + 1.2, "no field data", fontsize=5.8,
                color="gray", transform=ax.get_yaxis_transform())
    for setting in ["E2_field_only", "E3_pv_then_field"]:
        sub = R[(R.model == model) & (R.setting == setting)]
        if not len(sub):
            continue
        g = sub.groupby("n_field_train")["pd_f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, capsize=2, ms=3.5, lw=1.1,
                    label={"E2_field_only": "ImageNet init.", "E3_pv_then_field": "PlantVillage init."}[setting],
                    **STYLE[setting])
    ax.set_xscale("log"); ax.set_title(NICE[model]); ax.set_xlabel("PlantDoc training images")
    ticks = sorted(R[R.setting != "E1_zeroshot"].n_field_train.unique())
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=6.2)
    ax.minorticks_off(); ax.grid(linewidth=0.3, alpha=0.5)
axes[0].set_ylabel("PlantDoc test macro-F1 (%)")
axes[0].legend(frameon=False, loc="lower right", fontsize=6)
fig.tight_layout(w_pad=1.0)
fig.savefig(FIG / "fig_field_finetune.pdf"); fig.savefig(FIG / "fig_field_finetune.png", dpi=250)
print("saved", FIG / "fig_field_finetune.pdf")

# ---------------------------------------------------------------- numbers for the text
out = []
for model in [m for m in NICE if m in set(R.model)]:
    z = R[(R.model == model) & (R.setting == "E1_zeroshot")]
    if len(z):
        out.append(f"{NICE[model]}: zero-shot PlantDoc F1 {z.pd_f1.mean()*100:.1f} "
                   f"(clean {z.pdclean_f1.mean()*100:.1f}), PV F1 {z.pv_f1.mean()*100:.1f}")
    for setting in ["E2_field_only", "E3_pv_then_field"]:
        for frac in sorted(R[R.setting == setting].frac.unique()):
            sub = R[(R.model == model) & (R.setting == setting) & (R.frac == frac)]
            if len(sub):
                out.append(f"{NICE[model]} {setting} {int(frac*100):>3}% (n={int(sub.n_field_train.iloc[0])}): "
                           f"PlantDoc F1 {sub.pd_f1.mean()*100:.1f}±{sub.pd_f1.std()*100:.1f} | "
                           f"clean {sub.pdclean_f1.mean()*100:.1f} | PV after fine-tuning {sub.pv_f1.mean()*100:.1f}")
    full3 = R[(R.model == model) & (R.setting == "E3_pv_then_field") & (R.frac == 1.0)]
    full2 = R[(R.model == model) & (R.setting == "E2_field_only") & (R.frac == 1.0)]
    if len(z) and len(full3):
        out.append(f"  -> {NICE[model]}: field fine-tuning lifts PlantDoc F1 by "
                   f"{(full3.pd_f1.mean()-z.pd_f1.mean())*100:+.1f} points; "
                   f"PV pre-training adds {(full3.pd_f1.mean()-full2.pd_f1.mean())*100:+.1f} points over ImageNet only; "
                   f"PV F1 falls from {z.pv_f1.mean()*100:.1f} to {full3.pv_f1.mean()*100:.1f} after fine-tuning")
(RES / "paper_numbers.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
