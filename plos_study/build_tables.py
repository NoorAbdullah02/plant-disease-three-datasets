"""Builds the final LaTeX table snippets used in paper/main.tex from the CSVs
produced by analyze_study.py."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "csv"
TAB = HERE / "tables"; TAB.mkdir(exist_ok=True)

LABEL = {"resnet50_base": "ResNet50", "resnet50_se": "ResNet50+SE", "resnet50_cw": "ResNet50+CW",
         "resnet50_se_cw": "ResNet50+SE+CW", "mobilenetv3_large_100": "MobileNetV3-Large",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny",
         "vit_small_patch16_224": "ViT-S/16"}
MAIN_ORDER = ["resnet50_base", "resnet50_se", "resnet50_cw", "resnet50_se_cw",
              "mobilenetv3_large_100", "efficientnet_b0", "convnext_tiny", "vit_small_patch16_224"]
DS_LABEL = {"plantvillage15": "PlantVillage-15", "corn4": "Corn/Maize", "mango8": "Mango"}

summary = pd.read_csv(CSV / "summary_mean_std.csv")
eff = pd.DataFrame(json.loads(l) for l in open(HERE / "logs" / "efficiency.jsonl"))
ci = pd.read_csv(CSV / "bootstrap_ci.csv")
mcnemar = pd.read_csv(CSV / "mcnemar_matrix.csv")
calib = pd.read_csv(CSV / "calibration.csv")
perclass = pd.read_csv(CSV / "per_class_f1.csv")


def eff_lookup(variant, ds):
    row = eff[(eff.variant == variant) & (eff.dataset == ds)]
    return row.n_params.values[0], row.latency_ms.values[0]


# ---- Table: main 8-architecture benchmark, all 3 datasets, mean+-std macro-F1 ----
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{8-architecture benchmark, 5-fold stratified CV (mean $\pm$ std macro-F1), all three datasets.} "
          r"Params/latency measured once per architecture at 224$\times$224, batch size 1.}",
          r"\begin{tabular}{|l|r|r|l|l|l|}", r"\hline",
          r"\textbf{Architecture} & \textbf{Params (M)} & \textbf{Latency (ms)} & "
          r"\textbf{PlantVillage-15} & \textbf{Corn/Maize} & \textbf{Mango} \\ \thickhline"]
for cond in MAIN_ORDER:
    variant = "resnet50_base" if cond == "resnet50_cw" else ("resnet50_se" if cond == "resnet50_se_cw" else cond)
    p, lat = eff_lookup(variant, "plantvillage15")
    cells = []
    for ds in ["plantvillage15", "corn4", "mango8"]:
        row = summary[(summary.dataset == ds) & (summary.condition == cond)]
        cells.append(f"{row.f1_mean.values[0]*100:.2f} $\\pm$ {row.f1_std.values[0]*100:.2f}")
    lines.append(f"{LABEL[cond]} & {p/1e6:.2f} & {lat:.2f} & " + " & ".join(cells) + r" \\ \hline")
lines += [r"\end{tabular}", r"\label{table_main8}", r"\end{table}"]
(TAB / "main8_benchmark.tex").write_text("\n".join(lines))

# ---- Table: McNemar significance of SE/CW tweaks vs plain ResNet50 (within-family) ----
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{McNemar's exact test: do the proposed SE-attention / class-weighting tweaks "
          r"significantly change ResNet50's predictions?} Pooled over all 5 test folds per dataset. "
          r"$n_{\text{only }A}$/$n_{\text{only }B}$: images only model $A$/$B$ got right.}",
          r"\begin{tabular}{|l|l|l|l|l|}", r"\hline",
          r"\textbf{Dataset} & \textbf{Comparison} & $n_{\text{only }A}$ & $n_{\text{only }B}$ & \textbf{p-value} \\ \thickhline"]
pairs = [("resnet50_base", "resnet50_se", "ResNet50 vs.\\ +SE"),
         ("resnet50_base", "resnet50_cw", "ResNet50 vs.\\ +CW"),
         ("resnet50_base", "resnet50_se_cw", "ResNet50 vs.\\ +SE+CW")]
for ds in ["plantvillage15", "corn4", "mango8"]:
    for a, b, lab in pairs:
        row = mcnemar[(mcnemar.dataset == ds) & (
            ((mcnemar.model_a == a) & (mcnemar.model_b == b)) | ((mcnemar.model_a == b) & (mcnemar.model_b == a)))]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        sig = "*" if r.pvalue < 0.05 else ""
        lines.append(f"{DS_LABEL[ds]} & {lab} & {int(r.n_a_only)} & {int(r.n_b_only)} & {r.pvalue:.3f}{sig} \\\\ \\hline")
lines += [r"\end{tabular}", r"\begin{flushleft}*$p<0.05$.\end{flushleft}", r"\label{table_mcnemar_tweaks}", r"\end{table}"]
(TAB / "mcnemar_tweaks.tex").write_text("\n".join(lines))

# ---- Table: McNemar significance of ResNet50+SE+CW vs the 4 other architecture families ----
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{McNemar's exact test: ResNet50+SE+CW vs.\ the four other architecture families.}}",
          r"\begin{tabular}{|l|l|l|}", r"\hline",
          r"\textbf{Dataset} & \textbf{ResNet50+SE+CW vs.} & \textbf{p-value} \\ \thickhline"]
others = ["mobilenetv3_large_100", "efficientnet_b0", "convnext_tiny", "vit_small_patch16_224"]
for ds in ["plantvillage15", "corn4", "mango8"]:
    for o in others:
        row = mcnemar[(mcnemar.dataset == ds) & (
            ((mcnemar.model_a == "resnet50_se_cw") & (mcnemar.model_b == o)) |
            ((mcnemar.model_a == o) & (mcnemar.model_b == "resnet50_se_cw")))]
        r = row.iloc[0]
        sig = "*" if r.pvalue < 0.05 else ""
        lines.append(f"{DS_LABEL[ds]} & {LABEL[o]} & {r.pvalue:.2e}{sig} \\\\ \\hline".replace("e-0", r"\\times 10^{-") )
# simpler: redo without the broken replace above
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{McNemar's exact test: ResNet50+SE+CW vs.\ the four other architecture families.}}",
          r"\begin{tabular}{|l|l|l|}", r"\hline",
          r"\textbf{Dataset} & \textbf{ResNet50+SE+CW vs.} & \textbf{p-value} \\ \thickhline"]
for ds in ["plantvillage15", "corn4", "mango8"]:
    for o in others:
        row = mcnemar[(mcnemar.dataset == ds) & (
            ((mcnemar.model_a == "resnet50_se_cw") & (mcnemar.model_b == o)) |
            ((mcnemar.model_a == o) & (mcnemar.model_b == "resnet50_se_cw")))]
        r = row.iloc[0]
        pv = r.pvalue
        pv_str = f"{pv:.3f}" if pv >= 0.001 else f"{pv:.1e}"
        sig = "*" if pv < 0.05 else ""
        lines.append(f"{DS_LABEL[ds]} & {LABEL[o]} & {pv_str}{sig} \\\\ \\hline")
lines += [r"\end{tabular}", r"\begin{flushleft}*$p<0.05$.\end{flushleft}", r"\label{table_mcnemar_arch}", r"\end{table}"]
(TAB / "mcnemar_architectures.tex").write_text("\n".join(lines))

# ---- Table: calibration, all 3 datasets ----
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{Calibration of ResNet50+SE+CW on all three datasets} (pooled over 5 folds).}",
          r"\begin{tabular}{|l|l|l|l|l|}", r"\hline",
          r"\textbf{Dataset} & \textbf{Accuracy} & \textbf{Mean confidence} & \textbf{ECE} & \textbf{Brier score} \\ \thickhline"]
for _, r in calib.iterrows():
    lines.append(f"{DS_LABEL[r.dataset]} & {r.accuracy*100:.2f}\\% & {r.mean_conf*100:.2f}\\% & "
                  f"{r.ece:.4f} & {r.brier:.4f} \\\\ \\hline")
lines += [r"\end{tabular}", r"\label{table_calibration}", r"\end{table}"]
(TAB / "calibration_all3.tex").write_text("\n".join(lines))

# ---- Table: ablation study, PlantVillage, mean+-std over 5 folds ----
abl_conds = [("resnet50_base", "Baseline"), ("A1_no_pretrain", "No pretraining"),
             ("A2_frozen_backbone", "Frozen backbone (linear probe)"), ("A3_no_aug", "No augmentation"),
             ("A4_flip_only", "Horizontal flip only"), ("A5_flip_rot", "Flip + rotation"),
             ("A6_strong_aug", "Strong augmentation"), ("A8_res128", "Resolution 128px"),
             ("A9_label_smooth", "Label smoothing 0.1")]
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{Ablation study on PlantVillage-15, 5-fold stratified CV (mean $\pm$ std macro-F1).}}",
          r"\begin{tabular}{|l|l|l|}", r"\hline",
          r"\textbf{Configuration} & \textbf{Test macro-F1} & $\Delta$ \textbf{vs.\ baseline} \\ \thickhline"]
base_f1 = summary[(summary.dataset == "plantvillage15") & (summary.condition == "resnet50_base")].f1_mean.values[0]
for cond, label in abl_conds:
    row = summary[(summary.dataset == "plantvillage15") & (summary.condition == cond)]
    f1m, f1s = row.f1_mean.values[0], row.f1_std.values[0]
    delta = (f1m - base_f1) * 100
    dstr = "---" if cond == "resnet50_base" else f"{delta:+.2f}"
    lines.append(f"{label} & {f1m*100:.2f} $\\pm$ {f1s*100:.2f} & {dstr} \\\\ \\hline")
lines += [r"\end{tabular}", r"\label{table_ablation}", r"\end{table}"]
(TAB / "ablation_5fold.tex").write_text("\n".join(lines))

# ---- Table: per-class F1, weakest classes per dataset (resnet50_se_cw) ----
lines = [r"\begin{table}[!ht]", r"\centering",
          r"\caption{\textbf{Three weakest classes per dataset by F1} (ResNet50+SE+CW, pooled 5-fold predictions).}",
          r"\begin{tabular}{|l|l|l|l|}", r"\hline",
          r"\textbf{Dataset} & \textbf{Class} & \textbf{F1} & \textbf{N (test, pooled)} \\ \thickhline"]
for ds in ["plantvillage15", "corn4", "mango8"]:
    sub = perclass[perclass.dataset == ds].sort_values("f1").head(3)
    for _, r in sub.iterrows():
        cname = r.class_name.replace("_", "\\_")
        lines.append(f"{DS_LABEL[ds]} & {cname} & {r.f1:.4f} & {int(r.n_test)} \\\\ \\hline")
lines += [r"\end{tabular}", r"\label{table_perclass_weak}", r"\end{table}"]
(TAB / "per_class_weakest.tex").write_text("\n".join(lines))

print("tables written:")
for f in sorted(TAB.glob("*.tex")):
    print(" ", f.name)
