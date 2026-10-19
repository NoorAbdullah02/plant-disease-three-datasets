"""Rebuilds tables/ : ready-to-paste LaTeX tables.

    python scripts/build_tables.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
REPO=Path(__file__).resolve().parent.parent
LOGS=REPO/"logs"; OUT=REPO/"tables"; OUT.mkdir(exist_ok=True)
M=pd.DataFrame([json.loads(l) for l in open(LOGS/"runs_main_study.jsonl")])
E=pd.DataFrame([json.loads(l) for l in open(LOGS/"runs_ablation_extended.jsonl")])
P=pd.DataFrame([json.loads(l) for l in open(LOGS/"runs_pp2020.jsonl")])
B=pd.DataFrame([json.loads(l) for l in open(LOGS/"runs_bracol.jsonl")])
eff=pd.read_csv(REPO/"csv/efficiency.csv").set_index("model")
NICE={"resnet18":"ResNet-18","resnet50":"ResNet-50","mobilenetv3_large_100":"MobileNetV3-L",
      "efficientnet_b0":"EfficientNet-B0","convnext_tiny":"ConvNeXt-T","vit_small_patch16_224":"ViT-S/16"}
CITE={"resnet18":"he2016deep","resnet50":"he2016deep","mobilenetv3_large_100":"howard2019searching",
      "efficientnet_b0":"tan2019efficientnet","convnext_tiny":"liu2022convnet","vit_small_patch16_224":"dosovitskiy2021image"}
PRE={"resnet18":"IN-1k","resnet50":"IN-1k","mobilenetv3_large_100":"IN-1k","efficientnet_b0":"IN-1k",
     "convnext_tiny":"IN-12k $\\rightarrow$ 1k","vit_small_patch16_224":"IN-21k $\\rightarrow$ 1k"}
ORDER=list(NICE)
pm=lambda s: f"{s.mean()*100:.2f}$\\pm${s.std()*100:.2f}"
def write(name, text): (OUT/f"{name}.tex").write_text(text+"\n"); print("table:", name)

# 1 -------- architectures on PlantVillage (+ efficiency)
C=M[M.part=="CMP"]; rows=[]
for m in ORDER:
    s=C[C.model==m]; e=eff.loc[NICE[m]]
    rows.append(f"{NICE[m]} \\cite{{{CITE[m]}}} & {PRE[m]} & {pm(s.test_acc)} & {pm(s.test_prec)} & {pm(s.test_rec)} & "
                f"{pm(s.test_f1)} & {e.params_m:.1f} & {e.gmacs:.2f} & {e.latency_ms:.2f} & {e.throughput:,.0f} \\\\")
write("architectures_plantvillage", r"""\begin{table*}[t]
\caption{Architecture comparison on the PlantVillage test set (10{,}858 images; 20\% of the data used for training). Mean $\pm$ std over three seeds; precision, recall and F1 are macro-averaged. Latency: batch size 1, FP32; throughput: batch size 128, BF16.}
\label{tab:arch}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccc rrrr@{}}
\toprule
Model & Pre-training & Accuracy (\%) & Precision (\%) & Recall (\%) & Macro-F1 (\%) & Params (M) & GMACs & Latency (ms) & Throughput (img/s) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# 2 -------- zero-shot transfer to Plant Pathology 2020
rows=[f"{NICE[m]} & {pm(C[C.model==m].test_f1)} & {pm(C[C.model==m].PlantPath2020_acc)} & {pm(C[C.model==m].PlantPath2020_f1)} \\\\"
      for m in ORDER]
write("zero_shot_pp2020", r"""\begin{table}[t]
\caption{Zero-shot transfer: models trained on PlantVillage only, tested on the orchard photographs of Plant Pathology 2020 without any fine-tuning (1{,}730 images, three classes; chance accuracy 33.3\%). Mean $\pm$ std over three seeds.}
\label{tab:zeroshot}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccc@{}}
\toprule
 & PlantVillage & \multicolumn{2}{c}{Plant Pathology 2020} \\
\cmidrule(lr){2-2}\cmidrule(l){3-4}
Model & Macro-F1 & Accuracy & Macro-F1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}""")

# 3 -------- ablation, two architectures
A=M[M.part=="ABL"]; CV=E[E.tag=="convnext"]; LONG=E[E.tag=="long"]
NAMES={'A0':'Baseline (ImageNet init., full fine-tuning, default augmentation, 224 px)',
 'A1':'No ImageNet pre-training (random initialization)','A2':'Frozen backbone (linear probe)',
 'A3':'No data augmentation','A4':'Horizontal flip only','A5':'Flip + rotation (no color jitter)',
 'A6':'Strong augmentation ($+$ vertical flip, $\\pm30^\\circ$, jitter $\\pm30\\%$, random resized crop)',
 'A7':'Trained on segmented (background-removed) images','A8':'Input resolution 128 px',
 'A9':'Label smoothing 0.1 \\cite{szegedy2016rethinking}'}
rows=[]
for aid in sorted(NAMES):
    r=A[A.ablation==aid]; c=CV[CV.ablation==aid]
    rows.append(f"{aid} & {NAMES[aid]} & {pm(r.pv_color_f1)} & {pm(r.pv_segmented_f1)} & {pm(r.PlantPath2020_f1)} & "
                f"{pm(c.pv_color_f1)} & {pm(c.pv_segmented_f1)} & {pm(c.PlantPath2020_f1)} \\\\")
write("ablation_two_architectures", r"""\begin{table*}[t]
\caption{Ablation study repeated on two architectures (macro-F1, \%, mean $\pm$ std over three seeds, 15 epochs). Each row changes one component of the baseline A0. PV-color / PV-segm.: PlantVillage test set in its original and background-removed form (the same leaves). PP2020: Plant Pathology 2020 without fine-tuning.}
\label{tab:ablation}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}ll ccc ccc@{}}
\toprule
 & & \multicolumn{3}{c}{ResNet-18} & \multicolumn{3}{c}{ConvNeXt-T} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
ID & Setting & PV-color & PV-segm. & PP2020 & PV-color & PV-segm. & PP2020 \\
\midrule
""" + rows[0] + "\n\\midrule\n" + "\n".join(rows[1:]) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# 4 -------- longer schedule
rows=[]
for aid in ["A0","A1"]:
    s15=A[A.ablation==aid]; s30=LONG[LONG.ablation==aid]
    rows.append(f"{aid} & {NAMES[aid].split(' (')[0]} & {pm(s15.pv_color_f1)} & {pm(s30.pv_color_f1)} \\\\")
write("longer_schedule", r"""\begin{table}[t]
\caption{Effect of a longer schedule on the pre-training ablation (ResNet-18, PlantVillage macro-F1, \%, three seeds). The gap caused by removing ImageNet pre-training shrinks from 7.31 to 2.61 points when training runs for 30 instead of 15 epochs.}
\label{tab:long}
\centering\footnotesize
\begin{tabular}{@{}llcc@{}}
\toprule
ID & Setting & 15 epochs & 30 epochs \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# 5 -------- training-set size
D=M[M.part=="DS"]; rows=[]
for m in ["resnet18","efficientnet_b0"]:
    first=True
    for frac in sorted(D.frac.unique()):
        s=D[(D.model==m)&(D.frac==frac)]
        rows.append(f"{'\\multirow{5}{*}{'+NICE[m]+'}' if first else ''} & {int(frac*100)}\\% & {int(s.n_train.iloc[0]):,} & "
                    f"{pm(s.test_f1)} & {pm(s.PlantPath2020_f1)} \\\\"); first=False
    rows.append(r"\midrule")
rows[-1]=r"\bottomrule"
write("training_set_size", r"""\begin{table}[t]
\caption{Effect of the PlantVillage training-set size (macro-F1, \%, mean $\pm$ std over three seeds). $N$: number of training images. Plant Pathology 2020 is evaluated without fine-tuning.}
\label{tab:size}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lrrcc@{}}
\toprule
Model & Data & $N$ & PlantVillage & Plant Path.\ 2020 \\
\midrule
""" + "\n".join(rows) + r"""
\end{tabular}}
\end{table}""")

# 6 -------- fine-tuning on PP2020 and BRACOL
rows=[]
SET={"F1_zeroshot":"PlantVillage only (zero-shot)","F2_field_only":"ImageNet $\\rightarrow$ target",
     "F3_pv_then_field":"ImageNet $\\rightarrow$ PV $\\rightarrow$ target"}
for ds,R,score,n in [("Plant Path.\\ 2020",P,"pp_f1","n_field_train"),("BRACOL (coffee)",B,"bracol_f1","n_train")]:
    first=True
    for m in ["resnet18","convnext_tiny"]:
        for st in (["F1_zeroshot","F2_field_only","F3_pv_then_field"] if ds.startswith("Plant") else ["B1_imagenet","B2_pv_backbone"]):
            sub=R[(R.model==m)&(R.setting==st)]
            if not len(sub): continue
            full=sub[sub[n]==sub[n].max()]
            label={"F1_zeroshot":"zero-shot","F2_field_only":"ImageNet init.","F3_pv_then_field":"PlantVillage init.",
                   "B1_imagenet":"ImageNet init.","B2_pv_backbone":"PlantVillage init."}[st]
            rows.append(f"{ds if first else ''} & {NICE[m]} & {label} & {int(full[n].iloc[0]):,} & "
                        f"{pm(full[score])} \\\\"); first=False
    rows.append(r"\midrule")
rows[-1]=r"\bottomrule"
write("finetuning_targets", r"""\begin{table}[t]
\caption{Fine-tuning on the target dataset (macro-F1, \%, mean $\pm$ std over three seeds, all training images of the target). Plant Pathology 2020: 345 test images; BRACOL: 268 test images. BRACOL has no zero-shot row because its five coffee classes do not exist in PlantVillage.}
\label{tab:finetune}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lllrc@{}}
\toprule
Target & Model & Initialisation & Images & Macro-F1 \\
\midrule
""" + "\n".join(rows) + r"""
\end{tabular}}
\end{table}""")
# 7 -------- one model for all three datasets
J = pd.DataFrame([json.loads(l) for l in open(LOGS/"runs_joint_all.jsonl")])
e = J[J.seed == -1].iloc[0]
rows = [f"PlantVillage (10,858 images) & {e.pv_f1*100:.2f} & {e.pv_acc*100:.2f} \\\\",
        f"Plant Pathology 2020 (345) & {e.pp_f1*100:.2f} & {e.pp_acc*100:.2f} \\\\",
        f"BRACOL coffee (268) & {e.br_f1*100:.2f} & {e.br_acc*100:.2f} \\\\"]
write("joint_all_three_datasets", r"""\begin{table}[t]
\caption{One ConvNeXt-Small (ImageNet-12k, 288 px, 25 epochs, flip test-time augmentation, ensemble of three seeds) trained jointly on the training splits of all three datasets with a merged label space of 43 classes (38 PlantVillage + 5 coffee), evaluated on the three held-out test sets.}
\label{tab:jointall}
\centering\footnotesize
\begin{tabular}{@{}lcc@{}}
\toprule
Test set & Macro-F1 (\%) & Accuracy (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")
print("done")
