"""Post-hoc analysis of the 160-run study: per-condition mean+-std, pairwise
McNemar tests across the 8 main architectures, bootstrap 95% CI, per-class F1,
calibration (ECE/Brier), and pooled confusion matrices. Pure CPU, no GPU needed.
Writes CSV + LaTeX tables into csv/ and tables/.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from scipy.stats import binomtest


def mcnemar_exact(n10, n01):
    """Exact two-sided McNemar test via the binomial distribution (no statsmodels dependency)."""
    n = n10 + n01
    if n == 0:
        return 0.0, 1.0
    res = binomtest(min(n10, n01), n, 0.5, alternative="two-sided")
    return abs(n10 - n01), res.pvalue

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
PRED_DIR = LOGS / "preds"
CSV_DIR = HERE / "csv"; CSV_DIR.mkdir(exist_ok=True)
TAB_DIR = HERE / "tables"; TAB_DIR.mkdir(exist_ok=True)

MAIN_CONDS = ["resnet50_base", "resnet50_se", "resnet50_cw", "resnet50_se_cw",
              "mobilenetv3_large_100", "efficientnet_b0", "convnext_tiny", "vit_small_patch16_224"]
ABLATION_CONDS = ["resnet50_base", "A1_no_pretrain", "A2_frozen_backbone", "A3_no_aug",
                   "A4_flip_only", "A5_flip_rot", "A6_strong_aug", "A8_res128", "A9_label_smooth"]
DATASETS = ["plantvillage15", "corn4", "mango8"]
LABEL = {"resnet50_base": "ResNet50", "resnet50_se": "ResNet50+SE", "resnet50_cw": "ResNet50+CW",
         "resnet50_se_cw": "ResNet50+SE+CW", "mobilenetv3_large_100": "MobileNetV3-L",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
         "vit_small_patch16_224": "ViT-S/16"}

rows = [json.loads(l) for l in open(LOGS / "runs.jsonl")]
df = pd.DataFrame(rows)
eff = pd.DataFrame(json.loads(l) for l in open(LOGS / "efficiency.jsonl"))


def load_pooled(dataset, cond):
    """Concatenate all 5 folds' (true, pred, conf) for one dataset/condition.
    Fold assignment is identical across conditions for the same dataset, so
    pooled arrays from two conditions are sample-aligned fold-by-fold."""
    trues, preds, confs = [], [], []
    for k in range(5):
        run_id = f"{dataset}__{cond}__fold{k}"
        d = np.load(PRED_DIR / f"{run_id}.npz")
        trues.append(d["true"]); preds.append(d["pred"]); confs.append(d["conf"])
    return np.concatenate(trues), np.concatenate(preds), np.concatenate(confs)


# ---- 1. summary table: mean +- std macro-F1/acc per (dataset, condition) ----
summary_rows = []
for ds in DATASETS:
    for cond in set(MAIN_CONDS) | set(ABLATION_CONDS):
        sub = df[(df.dataset == ds) & (df.condition == cond)]
        if len(sub) == 0:
            continue
        summary_rows.append(dict(
            dataset=ds, condition=cond,
            n_folds=len(sub),
            f1_mean=sub.test_f1.mean(), f1_std=sub.test_f1.std(),
            acc_mean=sub.test_acc.mean(), acc_std=sub.test_acc.std(),
            prec_mean=sub.test_prec.mean(), rec_mean=sub.test_rec.mean(),
        ))
summary = pd.DataFrame(summary_rows)
summary.to_csv(CSV_DIR / "summary_mean_std.csv", index=False)
print("=== summary (main conditions) ===")
print(summary[summary.condition.isin(MAIN_CONDS)].sort_values(["dataset", "condition"])
      .to_string(index=False))

# ---- 2. bootstrap 95% CI on macro-F1 per (dataset, condition), pooled predictions ----
rng = np.random.RandomState(0)


def bootstrap_f1_ci(true, pred, n_boot=2000):
    n = len(true)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        boots[b] = f1_score(true[idx], pred[idx], average="macro", zero_division=0)
    return np.percentile(boots, [2.5, 97.5])


ci_rows = []
for ds in DATASETS:
    for cond in MAIN_CONDS:
        true, pred, conf = load_pooled(ds, cond)
        f1 = f1_score(true, pred, average="macro", zero_division=0)
        lo, hi = bootstrap_f1_ci(true, pred)
        ci_rows.append(dict(dataset=ds, condition=cond, f1_pooled=f1, ci_lo=lo, ci_hi=hi))
ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(CSV_DIR / "bootstrap_ci.csv", index=False)
print("\n=== bootstrap 95% CI (pooled over 5 folds) ===")
print(ci_df.to_string(index=False))

# ---- 3. pairwise McNemar matrix across the 8 main architectures, per dataset ----
mcnemar_rows = []
for ds in DATASETS:
    pooled = {cond: load_pooled(ds, cond) for cond in MAIN_CONDS}
    true_ref = pooled[MAIN_CONDS[0]][0]
    for a, b in combinations(MAIN_CONDS, 2):
        true_a, pred_a, _ = pooled[a]
        true_b, pred_b, _ = pooled[b]
        assert np.array_equal(true_a, true_b), f"fold alignment mismatch {ds} {a} vs {b}"
        correct_a = (pred_a == true_a)
        correct_b = (pred_b == true_b)
        n01 = int(np.sum(~correct_a & correct_b))   # a wrong, b right
        n10 = int(np.sum(correct_a & ~correct_b))   # a right, b wrong
        stat, pvalue = mcnemar_exact(n10, n01)
        mcnemar_rows.append(dict(dataset=ds, model_a=a, model_b=b, n_a_only=n10, n_b_only=n01,
                                  statistic=stat, pvalue=pvalue))
mcnemar_df = pd.DataFrame(mcnemar_rows)
mcnemar_df.to_csv(CSV_DIR / "mcnemar_matrix.csv", index=False)
print("\n=== McNemar: significant pairs (p<0.05) per dataset ===")
for ds in DATASETS:
    sig = mcnemar_df[(mcnemar_df.dataset == ds) & (mcnemar_df.pvalue < 0.05)]
    print(f"-- {ds}: {len(sig)}/{len(mcnemar_df[mcnemar_df.dataset==ds])} pairs significant")

# ---- 4. per-class F1 per dataset (using the best recipe, resnet50_se_cw) ----
CLASS_NAMES = {
    "plantvillage15": None,  # filled below from common_plos if needed
    "corn4": ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"],
    "mango8": ["Anthracnose", "Bacterial Canker", "Cutting Weevil", "Die Back",
               "Gall Midge", "Healthy", "Powdery Mildew", "Sooty Mould"],
}
sys.path.insert(0, str(HERE))
import common_plos as C
for ds in DATASETS:
    if CLASS_NAMES[ds] is None:
        _, _, classes = C.list_dataset(C.DATASETS[ds])
        CLASS_NAMES[ds] = classes

per_class_rows = []
for ds in DATASETS:
    true, pred, conf = load_pooled(ds, "resnet50_se_cw")
    classes = CLASS_NAMES[ds]
    f1s = f1_score(true, pred, average=None, labels=list(range(len(classes))), zero_division=0)
    for i, c in enumerate(classes):
        per_class_rows.append(dict(dataset=ds, class_name=c, f1=f1s[i],
                                    n_test=int(np.sum(true == i))))
per_class_df = pd.DataFrame(per_class_rows)
per_class_df.to_csv(CSV_DIR / "per_class_f1.csv", index=False)
print("\n=== per-class F1 (resnet50_se_cw), weakest 5 classes overall ===")
print(per_class_df.sort_values("f1").head(5).to_string(index=False))

# ---- 5. calibration: ECE + Brier per dataset (resnet50_se_cw) ----
def ece_brier(true, pred, conf, n_bins=10):
    correct = (true == pred).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(conf[m].mean() - correct[m].mean())
    brier = np.mean((conf - correct) ** 2)
    return ece, brier


calib_rows = []
for ds in DATASETS:
    true, pred, conf = load_pooled(ds, "resnet50_se_cw")
    ece, brier = ece_brier(true, pred, conf)
    calib_rows.append(dict(dataset=ds, ece=ece, brier=brier, mean_conf=conf.mean(),
                            accuracy=(true == pred).mean()))
calib_df = pd.DataFrame(calib_rows)
calib_df.to_csv(CSV_DIR / "calibration.csv", index=False)
print("\n=== calibration (resnet50_se_cw) ===")
print(calib_df.to_string(index=False))

# ---- 6. pooled confusion matrices per dataset (resnet50_se_cw) ----
for ds in DATASETS:
    true, pred, conf = load_pooled(ds, "resnet50_se_cw")
    cm = confusion_matrix(true, pred, labels=list(range(len(CLASS_NAMES[ds]))))
    np.save(CSV_DIR / f"confusion_{ds}.npy", cm)
    pd.DataFrame(cm, index=CLASS_NAMES[ds], columns=CLASS_NAMES[ds]).to_csv(CSV_DIR / f"confusion_{ds}.csv")

print("\n=== efficiency (params, latency) ===")
print(eff[eff.dataset == "plantvillage15"].to_string(index=False))

print("\nAll CSVs written to", CSV_DIR)
